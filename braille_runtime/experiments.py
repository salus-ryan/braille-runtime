"""
Experiment matrix system for comparing different configurations.

Supports running experiments comparing:
- byte+lookup
- braille_cell+lookup
- braille_cell+structured_braille
"""

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from itertools import product

from .state import ExperimentConfig


@dataclass
class ExperimentMatrix:
    """Matrix of experiment configurations."""

    corpus_ids: list[str]
    tokenizer_modes: list[str]
    embedding_modes: list[str]
    d_models: list[int]
    n_layers: list[int]
    n_heads: list[int]
    batch_sizes: list[int]
    learning_rates: list[float]

    def generate_configs(self) -> list[ExperimentConfig]:
        """
        Generate all experiment configurations from the matrix.

        Returns:
            List of ExperimentConfig instances
        """
        configs = []

        for corpus_id, tokenizer_mode, embedding_mode, d_model, n_layers, n_heads, batch_size, lr in product(
            self.corpus_ids,
            self.tokenizer_modes,
            self.embedding_modes,
            self.d_models,
            self.n_layers,
            self.n_heads,
            self.batch_sizes,
            self.learning_rates,
        ):
            experiment_id = f"{corpus_id}_{tokenizer_mode}_{embedding_mode}_d{d_model}_l{n_layers}_h{n_heads}_bs{batch_size}_lr{lr}"

            config = ExperimentConfig(
                experiment_id=experiment_id,
                corpus_id=corpus_id,
                corpus_version="",  # Will be filled when corpus is prepared
                tokenizer_mode=tokenizer_mode,
                embedding_mode=embedding_mode,
                d_model=d_model,
                n_layers=n_layers,
                n_heads=n_heads,
                d_ff=d_model * 4,
                max_seq_len=512,
                batch_size=batch_size,
                learning_rate=lr,
                weight_decay=0.01,
                gradient_accumulation_steps=1,
                max_grad_norm=1.0,
                use_mixed_precision=False,
                use_torch_compile=False,
                checkpoint_every_steps=100,
                checkpoint_every_minutes=10,
                eval_every_steps=100,
                max_checkpoints=3,
            )
            configs.append(config)

        return configs


class ExperimentTracker:
    """Tracks experiment results."""

    def __init__(self, results_path: str):
        """
        Initialize experiment tracker.

        Args:
            results_path: Path to results JSON file
        """
        self.results_path = Path(results_path)
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        self._results = self._load_results()

    def _load_results(self) -> dict:
        """Load results from disk."""
        if self.results_path.exists():
            with open(self.results_path, "r") as f:
                return json.load(f)
        return {"experiments": {}}

    def _save_results(self) -> None:
        """Save results to disk atomically."""
        temp_path = self.results_path.with_suffix(".tmp")
        with open(temp_path, "w") as f:
            json.dump(self._results, f, indent=2)
        temp_path.replace(self.results_path)

    def register_experiment(self, config: ExperimentConfig) -> None:
        """
        Register a new experiment.

        Args:
            config: Experiment configuration
        """
        if config.experiment_id not in self._results["experiments"]:
            self._results["experiments"][config.experiment_id] = {
                "config": asdict(config),
                "status": "pending",
                "started_at": None,
                "completed_at": None,
                "metrics": {},
                "error": None,
            }
            self._save_results()

    def update_status(
        self,
        experiment_id: str,
        status: str,
        metrics: dict | None = None,
        error: str | None = None,
    ) -> None:
        """
        Update experiment status.

        Args:
            experiment_id: Experiment identifier
            status: New status (pending, running, completed, failed)
            metrics: Optional metrics to update
            error: Optional error message
        """
        if experiment_id not in self._results["experiments"]:
            return

        exp = self._results["experiments"][experiment_id]
        exp["status"] = status

        if status == "running" and exp["started_at"] is None:
            exp["started_at"] = datetime.utcnow().isoformat()

        if status in ("completed", "failed"):
            exp["completed_at"] = datetime.utcnow().isoformat()

        if metrics:
            exp["metrics"].update(metrics)

        if error:
            exp["error"] = error

        self._save_results()

    def get_results(self) -> dict:
        """Get all experiment results."""
        return self._results

    def summarize(self) -> dict:
        """
        Summarize experiment results.

        Returns:
            Summary statistics
        """
        experiments = self._results["experiments"]

        total = len(experiments)
        completed = sum(1 for e in experiments.values() if e["status"] == "completed")
        failed = sum(1 for e in experiments.values() if e["status"] == "failed")
        running = sum(1 for e in experiments.values() if e["status"] == "running")
        pending = sum(1 for e in experiments.values() if e["status"] == "pending")

        return {
            "total": total,
            "completed": completed,
            "failed": failed,
            "running": running,
            "pending": pending,
        }


def get_default_matrix() -> ExperimentMatrix:
    """
    Get default experiment matrix.

    Returns:
        ExperimentMatrix with default configurations
    """
    return ExperimentMatrix(
        corpus_ids=["toy"],
        tokenizer_modes=["byte", "braille_cell"],
        embedding_modes=["lookup", "structured_braille"],
        d_models=[64, 128],
        n_layers=[1, 2],
        n_heads=[2, 4],
        batch_sizes=[16, 32],
        learning_rates=[1e-3, 5e-4],
    )


def get_comparison_matrix() -> ExperimentMatrix:
    """
    Get comparison matrix for the three key configurations.

    Returns:
        ExperimentMatrix with comparison configurations
    """
    return ExperimentMatrix(
        corpus_ids=["toy"],
        tokenizer_modes=["byte", "braille_cell", "braille_cell"],
        embedding_modes=["lookup", "lookup", "structured_braille"],
        d_models=[128],
        n_layers=[2],
        n_heads=[4],
        batch_sizes=[16],
        learning_rates=[1e-3],
    )
