#!/usr/bin/env python3
"""Evaluate models on all validation split types for Gate 2C (direct evaluation)."""

import json
import torch
from torch.utils.data import DataLoader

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
    from braille_runtime.checkpoint import load_checkpoint
    from braille_runtime.token_storage import TokenStream, MemmapDataset
    
    device = "cpu"
    
    # Load model
    model, tokenizer, _ = load_checkpoint(checkpoint_path, device=device)
    model.eval()
    
    # Load validation token stream
    token_stream = TokenStream(
        f"data/token_streams/{split_base_name}_val.npy",
        f"data/token_streams/{split_base_name}_val.json",
    )
    dataset = MemmapDataset(token_stream, seq_len=64)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
    
    # Evaluate
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)
            
            output = model(input_ids)
            
            # Handle if model returns tuple
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output
            
            # Compute loss
            batch_size, seq_len, vocab_size = logits.shape
            logits_flat = logits.view(-1, vocab_size)
            target_flat = target_ids.view(-1)
            
            loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.special_tokens.get("<pad>", -1))
            loss = loss_fn(logits_flat, target_flat)
            
            total_loss += loss.item() * input_ids.numel()
            total_tokens += input_ids.numel()
    
    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    return avg_loss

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
            print(f"  {split_type}: {loss:.3f}")
        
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
        random_loss = r['validation_losses'].get('random_token', float('inf'))
        doc_loss = r['validation_losses'].get('document', float('inf'))
        file_loss = r['validation_losses'].get('heldout_file', float('inf'))
        
        random_str = f"{random_loss:.3f}" if random_loss != float('inf') else "N/A"
        doc_str = f"{doc_loss:.3f}" if doc_loss != float('inf') else "N/A"
        file_str = f"{file_loss:.3f}" if file_loss != float('inf') else "N/A"
        
        print(f"{r['config']:<30} {random_str:<15} {doc_str:<15} {file_str:<15}")
    print("=" * 100)
    
    print("\nSaved results to runs/gate2b/validation_split_comparison.json")

if __name__ == "__main__":
    main()
