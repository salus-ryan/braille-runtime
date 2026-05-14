"""
Tests for atomic state and metrics system.
"""

import tempfile

from braille_runtime.state import (
    StateManager,
    MetricsLogger,
    CheckpointManager,
    TrainingState,
    ExperimentConfig,
)


def test_state_save_load():
    """Test atomic state save and load."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        state_path = f.name

    manager = StateManager(state_path)

    state = TrainingState(
        experiment_id="test",
        step=100,
        epoch=1,
        total_steps=1000,
        train_loss=2.5,
    )

    manager.save_state(state)

    loaded = manager.load_state()

    assert loaded is not None
    assert loaded.experiment_id == "test"
    assert loaded.step == 100
    assert loaded.train_loss == 2.5


def test_metrics_logging():
    """Test metrics logging in JSONL format."""
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        metrics_path = f.name

    logger = MetricsLogger(metrics_path)

    logger.log({"step": 1, "loss": 2.5})
    logger.log({"step": 2, "loss": 2.3})

    metrics = logger.load_metrics()

    assert len(metrics) == 2
    assert metrics[0]["step"] == 1
    assert metrics[1]["step"] == 2


def test_checkpoint_pruning():
    """Test checkpoint pruning."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = CheckpointManager(tmpdir, max_checkpoints=2)

        # Create dummy checkpoints
        for i in range(3):
            path = manager.get_checkpoint_path(i * 100)
            path.touch()

        manager.prune_checkpoints()

        checkpoints = manager.list_checkpoints()
        assert len(checkpoints) <= 2


def test_experiment_config():
    """Test experiment configuration."""
    config = ExperimentConfig(
        experiment_id="test_exp",
        corpus_id="toy",
        corpus_version="abc123",
        tokenizer_mode="braille_cell",
        embedding_mode="structured_braille",
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=512,
        max_seq_len=128,
        batch_size=16,
        learning_rate=1e-3,
        weight_decay=0.01,
    )

    assert config.experiment_id == "test_exp"
    assert config.gradient_accumulation_steps == 1
    assert config.max_checkpoints == 3
