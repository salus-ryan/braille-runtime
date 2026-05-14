#!/usr/bin/env python3
"""Evaluate models on all validation split types for Gate 2C."""

import json
import subprocess

# Configurations
CONFIGS = [
    ("byte_lookup", "runs/gate2b/byte_lookup/checkpoints/checkpoint_step_2000.pt", "byte", "lookup"),
    ("braille_cell_lookup", "runs/gate2b/braille_cell_lookup/checkpoints/checkpoint_step_2000.pt", "braille_cell", "lookup"),
    ("braille_cell_structured", "runs/gate2b/braille_cell_structured/checkpoints/checkpoint_step_2000.pt", "braille_cell", "structured_braille"),
]

# Validation split types
SPLIT_TYPES = [
    ("random_token", "gate2_2b181f9b307ee89a_{mode}_special"),
    ("document", "gate2_2b181f9b307ee89a_{mode}_special_doc"),
    ("heldout_file", "gate2_2b181f9b307ee89a_{mode}_special_file"),
]

def evaluate_on_split(config_name, checkpoint_path, tokenizer_mode, split_type, split_base_name):
    """Evaluate model on a specific validation split."""
    # Use CLI eval command
    cmd = [
        "/home/owner/braille-runtime/venv/bin/python3", "-m", "braille_runtime.cli", "eval",
        "--checkpoint", checkpoint_path,
        "--token-npy", f"data/token_streams/{split_base_name}_val.npy",
        "--token-json", f"data/token_streams/{split_base_name}_val.json",
        "--batch-size", "16",
        "--seq-len", "64",
    ]
    
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd="/home/owner/braille-runtime",
        env={"CUDA_VISIBLE_DEVICES": ""},
    )
    
    # Parse output for loss
    output_lines = result.stdout.split("\n")
    loss = None
    for line in output_lines:
        if "Loss:" in line or "loss" in line.lower():
            try:
                # Extract loss value
                parts = line.split()
                for i, part in enumerate(parts):
                    if "loss" in part.lower() or "Loss:" in part:
                        if i + 1 < len(parts):
                            loss = float(parts[i + 1])
                            break
            except (ValueError, IndexError):
                pass
    
    return loss

def main():
    """Main evaluation function."""
    results = []
    
    for config_name, checkpoint_path, tokenizer_mode, embedding_mode in CONFIGS:
        print(f"\nEvaluating {config_name}...")
        
        config_results = {
            "config": config_name,
            "tokenizer_mode": tokenizer_mode,
            "embedding_mode": embedding_mode,
            "validation_losses": {},
        }
        
        for split_type, split_template in SPLIT_TYPES:
            split_base_name = split_template.format(mode=tokenizer_mode)
            loss = evaluate_on_split(config_name, checkpoint_path, tokenizer_mode, split_type, split_base_name)
            config_results["validation_losses"][split_type] = loss
            print(f"  {split_type}: {loss if loss is not None else 'N/A'}")
        
        results.append(config_results)
    
    # Save results
    with open("runs/gate2b/validation_split_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Print summary table
    print("\n" + "=" * 100)
    print("Validation Loss Comparison by Split Type")
    print("=" * 100)
    print(f"{'Variant':<30} {'Random Token':<15} {'Document':<15} {'Heldout File':<15}")
    print("-" * 100)
    for r in results:
        random_loss = r['validation_losses'].get('random_token', 'N/A')
        doc_loss = r['validation_losses'].get('document', 'N/A')
        file_loss = r['validation_losses'].get('heldout_file', 'N/A')
        
        random_str = f"{random_loss:.3f}" if random_loss is not None else "N/A"
        doc_str = f"{doc_loss:.3f}" if doc_loss is not None else "N/A"
        file_str = f"{file_loss:.3f}" if file_loss is not None else "N/A"
        
        print(f"{r['config']:<30} {random_str:<15} {doc_str:<15} {file_str:<15}")
    print("=" * 100)
    
    print("\nSaved results to runs/gate2b/validation_split_comparison.json")

if __name__ == "__main__":
    main()
