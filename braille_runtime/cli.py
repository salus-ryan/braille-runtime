"""
CLI for braille-runtime.

Commands:
- train: Train a model on a corpus (simple)
- generate: Generate text from a checkpoint
- eval: Evaluate a model on a corpus (simple)
- corpus register: Register a corpus with versioning
- corpus prepare: Prepare token streams from corpus
- train-daemon: Resumable daemon training with advanced features
- resume: Resume a daemon training run
- status: Check status of a training run
- eval-run: Extended evaluation with cache and generation tests
- experiments run: Run experiment matrix
- experiments summarize: Summarize experiment results
"""

import argparse

import torch
from torch.utils.data import DataLoader

from .corpus import CorpusRegistry
from .dataset import TextDataset
from .eval import evaluate
from .experiments import ExperimentTracker, get_comparison_matrix
from .generate import generate
from .model import ModelConfig, SemanticTransformer
from .state import ExperimentConfig
from .tokenizer import SemanticTokenizer
from .token_storage import prepare_token_stream
from .train import train
from .trainer import ResumableTrainer


def train_cmd(args: argparse.Namespace) -> None:
    """Run training command."""
    print(f"Loading corpus from {args.corpus}")

    # Create tokenizer
    tokenizer = SemanticTokenizer(mode=args.mode, use_special_tokens=getattr(args, 'use_special_tokens', False))

    # Create dataset and dataloader
    dataset = TextDataset(args.corpus, tokenizer, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Create model
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        d_ff=args.d_ff,
        max_seq_len=args.seq_len,
        embedding_mode=args.embedding_mode,
    )
    model = SemanticTransformer(config)

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")

    # Train
    train(
        model,
        dataloader,
        optimizer,
        device=device,
        steps=args.steps,
        print_every=args.print_every,
        checkpoint_path=args.out,
    )

    print(f"Training complete. Checkpoint saved to {args.out}")


def generate_cmd(args: argparse.Namespace) -> None:
    """Run generation command."""
    print(f"Loading checkpoint from {args.checkpoint}")

    # Force CPU to avoid CUDA memory issues
    device = "cpu"

    # Load checkpoint
    from .checkpoint import load_checkpoint

    model, tokenizer, _ = load_checkpoint(args.checkpoint, device=device)

    print(f"Loaded model with config: {model.config}")
    print(f"Tokenizer mode: {tokenizer.mode}")

    # Generate
    output = generate(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        use_cache=False,  # Disable cache to avoid memory issues
        device=device,
    )

    print("\n" + "=" * 50)
    print("Generated output:")
    print("=" * 50)
    print(output)
    print("=" * 50)


def eval_cmd(args: argparse.Namespace) -> None:
    """Run evaluation command."""
    print(f"Loading checkpoint from {args.checkpoint}")

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load checkpoint
    from .checkpoint import load_checkpoint

    model, tokenizer, metadata = load_checkpoint(args.checkpoint, device=device)

    print(f"Loaded model with config: {model.config}")

    # Create dataset
    dataset = TextDataset(args.corpus, tokenizer, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # Evaluate
    results = evaluate(model, tokenizer, dataloader, device=device)

    print("\n" + "=" * 50)
    print("Evaluation Results:")
    print("=" * 50)
    print(f"Perplexity: {results['perplexity']:.2f}")
    print(f"Tokens/sec: {results['tokens_per_sec']:.2f}")
    print(f"Cache equivalence max diff: {results['cache_equivalence']['max_logit_diff']:.6e}")
    print(f"Cache equivalent: {results['cache_equivalence']['equivalent']}")
    print(f"Generation deterministic: {results['generation_determinism']['deterministic']}")
    print("=" * 50)


def corpus_register_cmd(args: argparse.Namespace) -> None:
    """Register a corpus with versioning."""
    registry = CorpusRegistry(args.registry_path)

    manifest = registry.register_corpus(
        corpus_id=args.corpus_id,
        file_paths=args.files,
        normalization_config={"lowercase": False, "normalize_whitespace": True, "strip_control_chars": True},
    )

    print(f"Registered corpus: {manifest.corpus_id}")
    print(f"Version: {manifest.version}")
    print(f"Files: {len(manifest.files)}")
    print(f"Total size: {manifest.total_size_bytes} bytes")


def corpus_prepare_cmd(args: argparse.Namespace) -> None:
    """Prepare token streams from corpus."""
    registry = CorpusRegistry(args.registry_path)
    manifest = registry.get_manifest(args.corpus_id)

    if manifest is None:
        print(f"Corpus {args.corpus_id} not found")
        return

    tokenizer = SemanticTokenizer(mode=args.tokenizer_mode, use_special_tokens=args.use_special_tokens)

    # Prepare train stream
    train_stream = prepare_token_stream(
        manifest, tokenizer, args.output_dir, split="train", split_ratio=args.split_ratio,
        add_eos_at_boundaries=args.add_eos_at_boundaries
    )
    print(f"Prepared train stream: {train_stream.data_path}")
    print(f"  Tokens: {train_stream.metadata.total_tokens}")

    # Prepare val stream
    val_stream = prepare_token_stream(
        manifest, tokenizer, args.output_dir, split="val", split_ratio=args.split_ratio,
        add_eos_at_boundaries=args.add_eos_at_boundaries
    )
    print(f"Prepared val stream: {val_stream.data_path}")
    print(f"  Tokens: {val_stream.metadata.total_tokens}")


def train_daemon_cmd(args: argparse.Namespace) -> None:
    """Run daemon training with resumability."""
    # Get corpus manifest
    registry = CorpusRegistry(args.registry_path)
    manifest = registry.get_manifest(args.corpus_id)

    if manifest is None:
        print(f"Corpus {args.corpus_id} not found")
        return

    # Load token streams
    tokenizer = SemanticTokenizer(mode=args.tokenizer_mode, use_special_tokens=args.use_special_tokens)
    from .token_storage import TokenStream

    # Add special_tokens suffix to filename if using special tokens
    special_suffix = "_special" if args.use_special_tokens else ""
    train_stream = TokenStream(
        f"{args.token_dir}/{manifest.corpus_id}_{manifest.version}_{args.tokenizer_mode}{special_suffix}_train.npy",
        f"{args.token_dir}/{manifest.corpus_id}_{manifest.version}_{args.tokenizer_mode}{special_suffix}_train.json",
    )
    val_stream = TokenStream(
        f"{args.token_dir}/{manifest.corpus_id}_{manifest.version}_{args.tokenizer_mode}{special_suffix}_val.npy",
        f"{args.token_dir}/{manifest.corpus_id}_{manifest.version}_{args.tokenizer_mode}{special_suffix}_val.json",
    )

    # Create experiment config
    config = ExperimentConfig(
        experiment_id=args.experiment_id,
        corpus_id=manifest.corpus_id,
        corpus_version=manifest.version,
        tokenizer_mode=args.tokenizer_mode,
        embedding_mode=args.embedding_mode,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        d_ff=args.d_ff,
        max_seq_len=args.seq_len,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        total_steps=args.steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        use_mixed_precision=args.use_mixed_precision,
        use_torch_compile=args.use_torch_compile,
        checkpoint_every_steps=args.checkpoint_every_steps,
        checkpoint_every_minutes=args.checkpoint_every_minutes,
        eval_every_steps=args.eval_every_steps,
        max_checkpoints=args.max_checkpoints,
    )

    # Create trainer
    trainer = ResumableTrainer(config, args.work_dir, train_stream, val_stream, tokenizer)

    # Define eval callback
    def eval_callback(state, metrics):
        from .daemon_eval import test_cache_equivalence_detailed, generate_samples

        # Cache equivalence test
        test_prompts = ["hello", "world", "test"]
        cache_results = test_cache_equivalence_detailed(trainer.model, tokenizer, test_prompts, trainer.device)

        # Generate samples
        samples = generate_samples(trainer.model, tokenizer, test_prompts, max_new_tokens=20, device=trainer.device)

        print(f"  Cache equivalence: {cache_results['all_equivalent']}")
        print(f"  Generated {len(samples)} samples")

    # Train
    trainer.train(eval_callback=eval_callback)


def resume_cmd(args: argparse.Namespace) -> None:
    """Resume a daemon training run."""
    from .state import StateManager

    state_manager = StateManager(f"{args.work_dir}/state.json")
    state = state_manager.load_state()

    if state is None:
        print("No state found to resume")
        return

    print(f"Resuming experiment: {state.experiment_id}")
    print(f"Current step: {state.step}")
    print(f"Status: {state.status}")

    # Load config and resume training
    # This would need to load the experiment config from somewhere
    # For now, just print status
    print("Resume functionality requires saved experiment config")


def status_cmd(args: argparse.Namespace) -> None:
    """Check status of a training run."""
    from .state import StateManager

    state_manager = StateManager(f"{args.work_dir}/state.json")
    state = state_manager.load_state()

    if state is None:
        print("No training state found")
        return

    print(f"Experiment: {state.experiment_id}")
    print(f"Status: {state.status}")
    print(f"Step: {state.step}/{state.total_steps}")
    print(f"Train loss: {state.train_loss:.4f}")
    print(f"Val loss: {state.val_loss if state.val_loss else 'N/A'}")
    print(f"Tokens/sec: {state.tokens_per_sec:.0f}")
    print(f"Last checkpoint: {state.last_checkpoint_time}")


def eval_run_cmd(args: argparse.Namespace) -> None:
    """Extended evaluation with cache and generation tests."""
    from .checkpoint import load_checkpoint
    from .daemon_eval import evaluate_with_cache, test_cache_equivalence_detailed, generate_samples

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer, _ = load_checkpoint(args.checkpoint, device=device)

    # Load token stream
    from .token_storage import TokenStream, MemmapDataset

    token_stream = TokenStream(args.token_npy, args.token_json)
    dataset = MemmapDataset(token_stream, args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # Evaluate
    results = evaluate_with_cache(model, dataloader, device)

    print("\n" + "=" * 50)
    print("Extended Evaluation Results:")
    print("=" * 50)
    print(f"Loss: {results['loss']:.4f}")
    print(f"Perplexity: {results['perplexity']:.2f}")
    print(f"Tokens/sec: {results['tokens_per_sec']:.0f}")
    print(f"Cache memory: {results['cache_memory_mb']:.2f} MB")
    print("=" * 50)

    # Cache equivalence test
    test_prompts = ["hello", "world", "test"]
    cache_results = test_cache_equivalence_detailed(model, tokenizer, test_prompts, device)
    print(f"\nCache equivalence: {cache_results['all_equivalent']}")
    print(f"  Max diff: {cache_results['overall_max_diff']:.6e}")

    # Generate samples
    samples = generate_samples(model, tokenizer, test_prompts, max_new_tokens=20, device=device)
    print("\nGenerated samples:")
    for sample in samples:
        print(f"  Prompt: {sample['prompt']}")
        print(f"  Output: {sample['output']}")


def experiments_run_cmd(args: argparse.Namespace) -> None:
    """Run experiment matrix."""
    matrix = get_comparison_matrix()
    configs = matrix.generate_configs()

    print(f"Generated {len(configs)} experiment configurations")

    tracker = ExperimentTracker(args.results_path)

    for config in configs:
        print(f"\nRegistering: {config.experiment_id}")
        tracker.register_experiment(config)

    print(f"\nRegistered {len(configs)} experiments")
    print("Use 'experiments summarize' to view results")


def experiments_summarize_cmd(args: argparse.Namespace) -> None:
    """Summarize experiment results."""
    tracker = ExperimentTracker(args.results_path)
    summary = tracker.summarize()

    print("\n" + "=" * 50)
    print("Experiment Summary:")
    print("=" * 50)
    print(f"Total: {summary['total']}")
    print(f"Completed: {summary['completed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Running: {summary['running']}")
    print(f"Pending: {summary['pending']}")
    print("=" * 50)


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="braille-runtime: A semantic model runtime")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command (simple)
    train_parser = subparsers.add_parser("train", help="Train a model (simple)")
    train_parser.add_argument("--corpus", type=str, required=True, help="Path to training corpus")
    train_parser.add_argument("--mode", type=str, default="braille_cell", help="Tokenizer mode")
    train_parser.add_argument("--embedding-mode", type=str, default="structured_braille", help="Embedding mode (lookup or structured_braille)")
    train_parser.add_argument("--steps", type=int, default=500, help="Number of training steps")
    train_parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    train_parser.add_argument("--seq-len", type=int, default=128, help="Sequence length")
    train_parser.add_argument("--d-model", type=int, default=128, help="Model dimension")
    train_parser.add_argument("--layers", type=int, default=2, help="Number of layers")
    train_parser.add_argument("--heads", type=int, default=4, help="Number of attention heads")
    train_parser.add_argument("--d-ff", type=int, default=512, help="Feed-forward dimension")
    train_parser.add_argument("--print-every", type=int, default=100, help="Print every N steps")
    train_parser.add_argument("--out", type=str, required=True, help="Checkpoint output path")
    train_parser.add_argument("--use-special-tokens", action="store_true", help="Use special tokens (BOS/EOS/PAD)")

    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate text")
    gen_parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    gen_parser.add_argument("--prompt", type=str, default="", help="Input prompt")
    gen_parser.add_argument("--max-new-tokens", type=int, default=100, help="Max tokens to generate")
    gen_parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    gen_parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling (0 to disable)")

    # Eval command (simple)
    eval_parser = subparsers.add_parser("eval", help="Evaluate a model (simple)")
    eval_parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    eval_parser.add_argument("--corpus", type=str, required=True, help="Path to evaluation corpus")
    eval_parser.add_argument("--seq-len", type=int, default=128, help="Sequence length")
    eval_parser.add_argument("--batch-size", type=int, default=16, help="Batch size")

    # Corpus register command
    corpus_reg_parser = subparsers.add_parser("corpus", help="Corpus management")
    corpus_subparsers = corpus_reg_parser.add_subparsers(dest="corpus_command", help="Corpus commands")

    corpus_register_parser = corpus_subparsers.add_parser("register", help="Register a corpus")
    corpus_register_parser.add_argument("--registry-path", type=str, default="data/corpus_registry.json", help="Path to registry")
    corpus_register_parser.add_argument("--corpus-id", type=str, required=True, help="Corpus identifier")
    corpus_register_parser.add_argument("--files", type=str, nargs="+", required=True, help="File paths")

    corpus_prepare_parser = corpus_subparsers.add_parser("prepare", help="Prepare token streams")
    corpus_prepare_parser.add_argument("--registry-path", type=str, default="data/corpus_registry.json", help="Path to registry")
    corpus_prepare_parser.add_argument("--corpus-id", type=str, required=True, help="Corpus identifier")
    corpus_prepare_parser.add_argument("--tokenizer-mode", type=str, default="braille_cell", help="Tokenizer mode")
    corpus_prepare_parser.add_argument("--output-dir", type=str, default="data/token_streams", help="Output directory")
    corpus_prepare_parser.add_argument("--split-ratio", type=float, default=0.9, help="Train/val split ratio")
    corpus_prepare_parser.add_argument("--use-special-tokens", action="store_true", help="Use special tokens (BOS/EOS/PAD)")
    corpus_prepare_parser.add_argument("--add-eos-at-boundaries", action="store_true", help="Add EOS token at document boundaries")

    # Train-daemon command
    daemon_parser = subparsers.add_parser("train-daemon", help="Resumable daemon training")
    daemon_parser.add_argument("--registry-path", type=str, default="data/corpus_registry.json", help="Path to registry")
    daemon_parser.add_argument("--corpus-id", type=str, required=True, help="Corpus identifier")
    daemon_parser.add_argument("--token-dir", type=str, default="data/token_streams", help="Token stream directory")
    daemon_parser.add_argument("--work-dir", type=str, required=True, help="Working directory")
    daemon_parser.add_argument("--experiment-id", type=str, required=True, help="Experiment identifier")
    daemon_parser.add_argument("--tokenizer-mode", type=str, default="braille_cell", help="Tokenizer mode")
    daemon_parser.add_argument("--embedding-mode", type=str, default="structured_braille", help="Embedding mode")
    daemon_parser.add_argument("--use-special-tokens", action="store_true", help="Use special tokens (BOS/EOS/PAD)")
    daemon_parser.add_argument("--steps", type=int, default=1000, help="Total training steps")
    daemon_parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    daemon_parser.add_argument("--seq-len", type=int, default=128, help="Sequence length")
    daemon_parser.add_argument("--d-model", type=int, default=128, help="Model dimension")
    daemon_parser.add_argument("--layers", type=int, default=2, help="Number of layers")
    daemon_parser.add_argument("--heads", type=int, default=4, help="Number of attention heads")
    daemon_parser.add_argument("--d-ff", type=int, default=512, help="Feed-forward dimension")
    daemon_parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    daemon_parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    daemon_parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Gradient accumulation steps")
    daemon_parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Max gradient norm")
    daemon_parser.add_argument("--use-mixed-precision", action="store_true", help="Use mixed precision")
    daemon_parser.add_argument("--use-torch-compile", action="store_true", help="Use torch.compile")
    daemon_parser.add_argument("--checkpoint-every-steps", type=int, default=100, help="Checkpoint every N steps")
    daemon_parser.add_argument("--checkpoint-every-minutes", type=int, default=10, help="Checkpoint every N minutes")
    daemon_parser.add_argument("--eval-every-steps", type=int, default=100, help="Evaluate every N steps")
    daemon_parser.add_argument("--max-checkpoints", type=int, default=3, help="Max checkpoints to keep")

    # Resume command
    resume_parser = subparsers.add_parser("resume", help="Resume training run")
    resume_parser.add_argument("--work-dir", type=str, required=True, help="Working directory")

    # Status command
    status_parser = subparsers.add_parser("status", help="Check training status")
    status_parser.add_argument("--work-dir", type=str, required=True, help="Working directory")

    # Eval-run command (extended)
    eval_run_parser = subparsers.add_parser("eval-run", help="Extended evaluation")
    eval_run_parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    eval_run_parser.add_argument("--token-npy", type=str, required=True, help="Path to token .npy file")
    eval_run_parser.add_argument("--token-json", type=str, required=True, help="Path to token metadata .json file")
    eval_run_parser.add_argument("--seq-len", type=int, default=128, help="Sequence length")
    eval_run_parser.add_argument("--batch-size", type=int, default=16, help="Batch size")

    # Experiments command
    exp_parser = subparsers.add_parser("experiments", help="Experiment management")
    exp_subparsers = exp_parser.add_subparsers(dest="exp_command", help="Experiment commands")

    exp_run_parser = exp_subparsers.add_parser("run", help="Run experiment matrix")
    exp_run_parser.add_argument("--results-path", type=str, default="data/experiments.json", help="Results path")

    exp_summarize_parser = exp_subparsers.add_parser("summarize", help="Summarize experiments")
    exp_summarize_parser.add_argument("--results-path", type=str, default="data/experiments.json", help="Results path")

    args = parser.parse_args()

    if args.command == "train":
        train_cmd(args)
    elif args.command == "generate":
        generate_cmd(args)
    elif args.command == "eval":
        eval_cmd(args)
    elif args.command == "corpus" and args.corpus_command == "register":
        corpus_register_cmd(args)
    elif args.command == "corpus" and args.corpus_command == "prepare":
        corpus_prepare_cmd(args)
    elif args.command == "train-daemon":
        train_daemon_cmd(args)
    elif args.command == "resume":
        resume_cmd(args)
    elif args.command == "status":
        status_cmd(args)
    elif args.command == "eval-run":
        eval_run_cmd(args)
    elif args.command == "experiments" and args.exp_command == "run":
        experiments_run_cmd(args)
    elif args.command == "experiments" and args.exp_command == "summarize":
        experiments_summarize_cmd(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
