"""
Resumable training loop with checkpointing, gradient accumulation, and advanced features.

Integrates:
- State management for resumability
- Checkpoint management with pruning
- Gradient accumulation
- Gradient clipping
- Optional mixed precision (AMP)
- Optional torch.compile
- Periodic evaluation
- Signal handling for emergency checkpoints
"""

import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .state import (
    StateManager,
    MetricsLogger,
    CheckpointManager,
    SignalHandler,
    TrainingState,
    ExperimentConfig,
)
from .model import SemanticTransformer, ModelConfig
from .tokenizer import SemanticTokenizer
from .checkpoint import save_checkpoint, load_checkpoint

if TYPE_CHECKING:
    from .token_storage import TokenStream


class ResumableTrainer:
    """Resumable trainer with advanced features."""

    def __init__(
        self,
        config: ExperimentConfig,
        work_dir: str,
        train_stream: "TokenStream",
        val_stream: "TokenStream",
        tokenizer: SemanticTokenizer,
    ):
        """
        Initialize resumable trainer.

        Args:
            config: Experiment configuration
            work_dir: Working directory for state, checkpoints, metrics
            train_stream: Training token stream
            val_stream: Validation token stream
            tokenizer: Tokenizer instance
        """
        self.config = config
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        self.train_stream = train_stream
        self.val_stream = val_stream
        self.tokenizer = tokenizer

        # Initialize managers
        self.state_manager = StateManager(str(self.work_dir / "state.json"))
        self.metrics_logger = MetricsLogger(str(self.work_dir / "metrics.jsonl"))
        self.checkpoint_manager = CheckpointManager(
            str(self.work_dir / "checkpoints"), max_checkpoints=config.max_checkpoints
        )
        self.signal_handler = SignalHandler(self.state_manager, self.checkpoint_manager)

        # Model and optimizer
        self.model: Optional[SemanticTransformer] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scaler: Optional[torch.cuda.amp.GradScaler] = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Training state
        self.state: Optional[TrainingState] = None
        self.last_checkpoint_time: float = 0

    def setup_model(self) -> None:
        """Setup model and optimizer."""
        model_config = ModelConfig(
            vocab_size=self.tokenizer.vocab_size,
            d_model=self.config.d_model,
            n_layers=self.config.n_layers,
            n_heads=self.config.n_heads,
            d_ff=self.config.d_ff,
            max_seq_len=self.config.max_seq_len,
            embedding_mode=self.config.embedding_mode,
        )
        self.model = SemanticTransformer(model_config).to(self.device)

        if self.config.use_torch_compile:
            self.model = torch.compile(self.model)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        if self.config.use_mixed_precision and self.device == "cuda":
            self.scaler = torch.cuda.amp.GradScaler()

    def load_checkpoint_if_exists(self) -> bool:
        """
        Load latest checkpoint if it exists.

        Returns:
            True if checkpoint was loaded
        """
        latest_checkpoint = self.checkpoint_manager.get_latest_checkpoint()
        if latest_checkpoint is None:
            return False

        print(f"Loading checkpoint from {latest_checkpoint}")
        self.model, loaded_tokenizer, _ = load_checkpoint(str(latest_checkpoint), self.device)

        # Load optimizer state
        checkpoint = torch.load(latest_checkpoint, map_location=self.device, weights_only=False)
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Load training state
        self.state = self.state_manager.load_state()
        if self.state is None:
            # Create initial state
            self.state = TrainingState(
                experiment_id=self.config.experiment_id,
                step=0,
                epoch=0,
                total_steps=self.config.total_steps,
                train_loss=0.0,
            )

        return True

    def save_checkpoint(self, is_emergency: bool = False) -> None:
        """
        Save checkpoint.

        Args:
            is_emergency: Whether this is an emergency checkpoint
        """
        if self.model is None or self.optimizer is None or self.state is None:
            return

        checkpoint_path = self.checkpoint_manager.get_checkpoint_path(self.state.step)

        # Save model checkpoint
        save_checkpoint(
            str(checkpoint_path),
            self.model,
            self.tokenizer,
            metadata={
                "step": self.state.step,
                "train_loss": self.state.train_loss,
                "val_loss": self.state.val_loss,
                "tokens_per_sec": self.state.tokens_per_sec,
                "is_emergency": is_emergency,
            },
        )

        # Save optimizer state
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()
        torch.save(checkpoint, checkpoint_path)

        # Update state
        self.state.checkpoint_path = str(checkpoint_path)
        self.state.last_checkpoint_time = datetime.utcnow().isoformat()
        self.state_manager.save_state(self.state)

        # Prune old checkpoints
        if not is_emergency:
            self.checkpoint_manager.prune_checkpoints()

        print(f"Checkpoint saved to {checkpoint_path}")

    def emergency_checkpoint(self) -> None:
        """Save emergency checkpoint on signal."""
        print("Saving emergency checkpoint...")
        self.save_checkpoint(is_emergency=True)

    def train_step(self, batch: dict) -> float:
        """
        Perform a single training step.

        Args:
            batch: Training batch

        Returns:
            Loss value
        """
        if self.model is None or self.optimizer is None:
            raise RuntimeError("Model not initialized")

        input_ids = batch["input_ids"].to(self.device)
        target_ids = batch["target_ids"].to(self.device)

        if self.config.use_mixed_precision and self.scaler is not None:
            with torch.cuda.amp.autocast():
                logits, _ = self.model(input_ids, use_cache=False)
                loss = nn.functional.cross_entropy(
                    logits.view(-1, logits.shape[-1]),
                    target_ids.view(-1),
                )

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)

            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            logits, _ = self.model(input_ids, use_cache=False)
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                target_ids.view(-1),
            )

            loss.backward()

            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )

            self.optimizer.step()

        self.optimizer.zero_grad()
        return loss.item()

    def evaluate(self, dataloader: DataLoader) -> dict:
        """
        Evaluate model on dataset.

        Args:
            dataloader: Evaluation dataloader

        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")

        self.model.eval()
        total_loss = 0
        total_tokens = 0
        start_time = time.time()

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                target_ids = batch["target_ids"].to(self.device)

                if self.config.use_mixed_precision:
                    with torch.cuda.amp.autocast():
                        logits, _ = self.model(input_ids, use_cache=False)
                        loss = nn.functional.cross_entropy(
                            logits.view(-1, logits.shape[-1]),
                            target_ids.view(-1),
                            reduction="sum",
                        )
                else:
                    logits, _ = self.model(input_ids, use_cache=False)
                    loss = nn.functional.cross_entropy(
                        logits.view(-1, logits.shape[-1]),
                        target_ids.view(-1),
                        reduction="sum",
                    )

                total_loss += loss.item()
                total_tokens += target_ids.numel()

        elapsed = time.time() - start_time

        if total_tokens == 0:
            # Handle empty dataset
            self.model.train()
            return {
                "loss": float("inf"),
                "tokens_per_sec": 0.0,
            }

        avg_loss = total_loss / total_tokens
        tokens_per_sec = total_tokens / elapsed

        self.model.train()

        return {
            "loss": avg_loss,
            "tokens_per_sec": tokens_per_sec,
        }

    def train(self, eval_callback: Optional[Callable] = None) -> None:
        """
        Main training loop.

        Args:
            eval_callback: Optional callback for evaluation
        """
        from .token_storage import MemmapDataset

        # Setup model
        self.setup_model()

        # Try to load checkpoint
        loaded = self.load_checkpoint_if_exists()
        if not loaded:
            self.state = TrainingState(
                experiment_id=self.config.experiment_id,
                step=0,
                epoch=0,
                total_steps=self.config.total_steps,
                train_loss=0.0,
            )

        # Setup datasets
        train_dataset = MemmapDataset(self.train_stream, self.config.max_seq_len)
        val_dataset = MemmapDataset(self.val_stream, self.config.max_seq_len)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
        )

        # Setup signal handler
        self.signal_handler.register_callback(self.emergency_checkpoint)
        self.signal_handler.setup()

        # Training loop
        self.model.train()
        accumulated_loss = 0
        accumulation_steps = 0
        start_time = time.time()

        while self.state.step < self.config.total_steps:
            if self.signal_handler.should_shutdown():
                print("Shutdown requested, saving emergency checkpoint...")
                self.save_checkpoint(is_emergency=True)
                break

            for batch in train_loader:
                if self.signal_handler.should_shutdown():
                    break

                loss = self.train_step(batch)
                accumulated_loss += loss
                accumulation_steps += 1

                # Step completed
                if accumulation_steps >= self.config.gradient_accumulation_steps:
                    self.state.step += 1
                    self.state.train_loss = accumulated_loss / accumulation_steps

                    # Log metrics
                    elapsed = time.time() - start_time
                    tokens_per_sec = (
                        self.state.step * self.config.batch_size * self.config.max_seq_len / elapsed
                    )

                    self.metrics_logger.log(
                        {
                            "step": self.state.step,
                            "train_loss": self.state.train_loss,
                            "tokens_per_sec": tokens_per_sec,
                        }
                    )

                    print(f"Step {self.state.step}/{self.config.total_steps} | "
                          f"Loss: {self.state.train_loss:.4f} | "
                          f"Tokens/sec: {tokens_per_sec:.0f}")

                    # Periodic evaluation
                    if self.state.step % self.config.eval_every_steps == 0:
                        val_metrics = self.evaluate(val_loader)
                        self.state.val_loss = val_metrics["loss"]
                        self.state.tokens_per_sec = val_metrics["tokens_per_sec"]

                        self.metrics_logger.log(
                            {
                                "step": self.state.step,
                                "val_loss": self.state.val_loss,
                                "val_tokens_per_sec": self.state.tokens_per_sec,
                            }
                        )

                        if eval_callback:
                            eval_callback(self.state, val_metrics)

                    # Periodic checkpoint
                    current_time = time.time()
                    time_since_checkpoint = current_time - self.last_checkpoint_time
                    should_checkpoint = (
                        self.state.step % self.config.checkpoint_every_steps == 0
                        or time_since_checkpoint >= self.config.checkpoint_every_minutes * 60
                    )

                    if should_checkpoint:
                        self.save_checkpoint()
                        self.last_checkpoint_time = current_time

                    accumulated_loss = 0
                    accumulation_steps = 0

                    if self.state.step >= self.config.total_steps:
                        break

            self.state.epoch += 1

        # Final checkpoint
        self.save_checkpoint()

        # Mark as completed
        self.state.status = "completed"
        self.state_manager.save_state(self.state)

        print("Training completed!")
