"""
Atomic state.json and metrics JSONL system for training daemon.

Provides:
- Atomic state file operations (write to temp, then rename)
- Metrics logging in JSONL format
- Checkpoint management
- Experiment tracking
"""

import json
import signal
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


@dataclass
class TrainingState:
    """Current training state."""
    experiment_id: str
    step: int
    epoch: int
    total_steps: int
    train_loss: float
    val_loss: float | None = None
    tokens_per_sec: float = 0.0
    checkpoint_path: str = ""
    optimizer_state: dict = field(default_factory=dict)
    rng_state: dict = field(default_factory=dict)
    last_checkpoint_time: str = ""
    status: str = "running"  # running, paused, completed, failed
    error_message: str = ""


@dataclass
class ExperimentConfig:
    """Experiment configuration."""
    experiment_id: str
    corpus_id: str
    corpus_version: str
    tokenizer_mode: str
    embedding_mode: str
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_seq_len: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    total_steps: int = 1000
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    use_mixed_precision: bool = False
    use_torch_compile: bool = False
    checkpoint_every_steps: int = 100
    checkpoint_every_minutes: int = 10
    eval_every_steps: int = 100
    max_checkpoints: int = 3


class StateManager:
    """Manages atomic state file operations."""

    def __init__(self, state_path: str):
        """
        Initialize state manager.

        Args:
            state_path: Path to state.json file
        """
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)

    def save_state(self, state: TrainingState) -> None:
        """
        Save state atomically.

        Args:
            state: Training state to save
        """
        temp_path = self.state_path.with_suffix(".tmp")
        with open(temp_path, "w") as f:
            json.dump(asdict(state), f, indent=2)
        temp_path.replace(self.state_path)

    def load_state(self) -> Optional[TrainingState]:
        """
        Load state from file.

        Returns:
            Training state or None if file doesn't exist
        """
        if not self.state_path.exists():
            return None

        with open(self.state_path, "r") as f:
            state_dict = json.load(f)
        return TrainingState(**state_dict)

    def delete_state(self) -> None:
        """Delete state file."""
        if self.state_path.exists():
            self.state_path.unlink()


class MetricsLogger:
    """Logs metrics in JSONL format."""

    def __init__(self, metrics_path: str):
        """
        Initialize metrics logger.

        Args:
            metrics_path: Path to metrics.jsonl file
        """
        self.metrics_path = Path(metrics_path)
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, metrics: dict[str, Any]) -> None:
        """
        Log a metrics entry.

        Args:
            metrics: Dictionary of metrics to log
        """
        metrics["timestamp"] = datetime.utcnow().isoformat()
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(metrics) + "\n")

    def load_metrics(self) -> list[dict[str, Any]]:
        """
        Load all metrics from file.

        Returns:
            List of metric dictionaries
        """
        if not self.metrics_path.exists():
            return []

        metrics = []
        with open(self.metrics_path, "r") as f:
            for line in f:
                metrics.append(json.loads(line))
        return metrics


class CheckpointManager:
    """Manages training checkpoints with pruning."""

    def __init__(self, checkpoint_dir: str, max_checkpoints: int = 3):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory for checkpoints
            max_checkpoints: Maximum number of checkpoints to keep
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints

    def get_checkpoint_path(self, step: int) -> Path:
        """
        Get checkpoint path for a step.

        Args:
            step: Training step

        Returns:
            Path to checkpoint file
        """
        return self.checkpoint_dir / f"checkpoint_step_{step}.pt"

    def list_checkpoints(self) -> list[Path]:
        """
        List all checkpoint files sorted by step.

        Returns:
            List of checkpoint paths
        """
        checkpoints = sorted(
            self.checkpoint_dir.glob("checkpoint_step_*.pt"),
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        return checkpoints

    def prune_checkpoints(self) -> None:
        """Remove old checkpoints beyond max_checkpoints."""
        checkpoints = self.list_checkpoints()
        while len(checkpoints) > self.max_checkpoints:
            oldest = checkpoints.pop(0)
            oldest.unlink()

    def get_latest_checkpoint(self) -> Optional[Path]:
        """
        Get the latest checkpoint.

        Returns:
            Path to latest checkpoint or None
        """
        checkpoints = self.list_checkpoints()
        return checkpoints[-1] if checkpoints else None


class SignalHandler:
    """Handles SIGINT/SIGTERM for emergency checkpointing."""

    def __init__(self, state_manager: StateManager, checkpoint_manager: CheckpointManager):
        """
        Initialize signal handler.

        Args:
            state_manager: State manager instance
            checkpoint_manager: Checkpoint manager instance
        """
        self.state_manager = state_manager
        self.checkpoint_manager = checkpoint_manager
        self.should_stop = False
        self.emergency_callback: Optional[callable] = None

    def register_callback(self, callback: callable) -> None:
        """
        Register emergency checkpoint callback.

        Args:
            callback: Function to call on signal
        """
        self.emergency_callback = callback

    def handle_signal(self, signum: int, frame) -> None:
        """Handle signal by setting stop flag and calling emergency callback."""
        print(f"\nReceived signal {signum}, initiating emergency shutdown...")
        self.should_stop = True

        if self.emergency_callback:
            self.emergency_callback()

    def setup(self) -> None:
        """Setup signal handlers."""
        signal.signal(signal.SIGINT, self.handle_signal)
        signal.signal(signal.SIGTERM, self.handle_signal)

    def should_shutdown(self) -> bool:
        """Check if shutdown is requested."""
        return self.should_stop
