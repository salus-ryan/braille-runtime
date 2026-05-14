#!/usr/bin/env python3
"""Comprehensive sampler quality evaluation for Gate 2D."""

import json
import torch
import numpy as np
import math
from collections import Counter

# Configurations
CONFIGS = [
    ("byte_lookup", "runs/gate2b/byte_lookup/checkpoints/checkpoint_step_2000.pt", "byte", "lookup"),
    ("braille_cell_lookup", "runs/gate2b/braille_cell_lookup/checkpoints/checkpoint_step_2000.pt", "braille_cell", "lookup"),
    ("braille_cell_structured", "runs/gate2b/braille_cell_structured/checkpoints/checkpoint_step_2000.pt", "braille_cell", "structured_braille"),
]

# Sampling modes
SAMPLING_MODES = [
    ("greedy", {"temperature": "0"}),
    ("temp_0.7", {"temperature": "0.7"}),
    ("temp_0.9", {"temperature": "0.9"}),
    ("top_k_40", {"temperature": "0.8", "top_k": "40"}),
    ("top_p_0.9", {"temperature": "0.8", "top_p": "0.9"}),
    ("rep_penalty_1.1", {"temperature": "0.8", "repetition_penalty": "1.1"}),
    ("rep_penalty_1.2", {"temperature": "0.8", "repetition_penalty": "1.2"}),
    ("no_repeat_2gram", {"temperature": "0.8", "no_repeat_ngram_size": "2"}),
]

PROMPTS = ["hello", "once upon a time", "the little girl", "machine learning", "data science"]
MAX_TOKENS = 100

def calculate_repetition_metrics_token_ids(token_ids, n):
    """Calculate n-gram repetition metrics on token IDs."""
    if len(token_ids) < n:
        return 0.0, 0
    
    ngrams = [tuple(token_ids[i:i+n]) for i in range(len(token_ids)-n+1)]
    ngram_counts = Counter(ngrams)
    repeated_instances = sum(count - 1 for count in ngram_counts.values() if count > 1)
    repetition_rate = repeated_instances / len(ngrams) if ngrams else 0
    return repetition_rate, len(ngrams)

def calculate_repetition_metrics_text(text, n):
    """Calculate n-gram repetition metrics on decoded text."""
    if len(text) < n:
        return 0.0
    
    ngrams = [text[i:i+n] for i in range(len(text)-n+1)]
    ngram_counts = Counter(ngrams)
    repeated_instances = sum(count - 1 for count in ngram_counts.values() if count > 1)
    repetition_rate = repeated_instances / len(ngrams) if ngrams else 0
    return repetition_rate

def calculate_distinct_n(text, n):
    """Calculate distinct-n metric (ratio of unique n-grams to total n-grams)."""
    if len(text) < n:
        return 0.0
    
    ngrams = [text[i:i+n] for i in range(len(text)-n+1)]
    if not ngrams:
        return 0.0
    
    unique_ngrams = len(set(ngrams))
    return unique_ngrams / len(ngrams)

def calculate_entropy_from_logits(logits):
    """Calculate entropy from logits."""
    # logits: (seq_len, vocab_size)
    probs = torch.softmax(logits, dim=-1)
    # Remove padding tokens (prob near 0)
    probs = probs[probs > 1e-10]
    if len(probs) == 0:
        return 0.0
    entropy = -torch.sum(probs * torch.log2(probs)).item()
    return entropy

def calculate_max_probability(logits):
    """Calculate max probability from logits."""
    probs = torch.softmax(logits, dim=-1)
    max_prob = torch.max(probs).item()
    return max_prob

def generate_with_sampling_direct(config_name, checkpoint_path, tokenizer_mode, embedding_mode, sampling_mode, sampling_args):
    """Generate samples with specific sampling parameters using direct model access."""
    from braille_runtime.checkpoint import load_checkpoint
    
    device = "cpu"
    model, tokenizer, _ = load_checkpoint(checkpoint_path, device=device)
    model.eval()
    
    results = []
    
    eos_id = tokenizer.special_tokens.get("<eos>", 258)
    
    for prompt in PROMPTS:
        # Encode prompt
        prompt_ids = tokenizer.encode(prompt)
        input_ids = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0).to(device)
        
        generated_ids = []
        all_logits = []
        
        with torch.no_grad():
            for step in range(MAX_TOKENS):
                # Forward pass
                output = model(input_ids)
                if isinstance(output, tuple):
                    logits = output[0]
                else:
                    logits = output
                
                # Get next token logits
                next_token_logits = logits[0, -1, :]
                all_logits.append(next_token_logits.cpu())
                
                # Apply sampling
                next_token_logits = next_token_logits.unsqueeze(0).unsqueeze(0)
                
                # Parse sampling arguments
                temperature = float(sampling_args.get("temperature", "1.0"))
                top_k = int(sampling_args.get("top_k", "0"))
                top_p = float(sampling_args.get("top_p", "1.0"))
                repetition_penalty = float(sampling_args.get("repetition_penalty", "1.0"))
                no_repeat_ngram_size = int(sampling_args.get("no_repeat_ngram_size", "0"))
                
                # Apply temperature
                next_token_logits = next_token_logits / temperature
                
                # Apply repetition penalty
                if repetition_penalty != 1.0:
                    for token_id in set(input_ids[0].tolist()):
                        next_token_logits[0, 0, token_id] /= repetition_penalty
                
                # Apply top-k
                if top_k > 0:
                    values, indices = torch.topk(next_token_logits, top_k)
                    next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                    next_token_logits.scatter_(2, indices, values)
                
                # Apply top-p (nucleus sampling)
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = False
                    indices_to_remove = sorted_indices_to_remove.scatter(2, sorted_indices, sorted_indices_to_remove)
                    next_token_logits.masked_fill_(indices_to_remove, float('-inf'))
                
                # Apply no-repeat ngram
                if no_repeat_ngram_size > 0:
                    current_context = input_ids[0].tolist()
                    for i in range(len(current_context) - no_repeat_ngram_size + 1):
                        ngram = tuple(current_context[i:i+no_repeat_ngram_size])
                        if len(ngram) == no_repeat_ngram_size:
                            banned_token = ngram[-1]
                            next_token_logits[0, 0, banned_token] = float('-inf')
                
                # Sample
                if temperature == 0.0:
                    # Greedy: use argmax
                    next_token = torch.argmax(next_token_logits[0, 0])
                else:
                    # Stochastic: use multinomial
                    probs = torch.softmax(next_token_logits, dim=-1)
                    # Clamp to avoid numerical issues
                    probs = torch.clamp(probs, min=1e-10, max=1.0)
                    probs = probs / probs.sum()
                    next_token = torch.multinomial(probs[0, 0], num_samples=1)
                
                # Check for EOS
                if next_token.item() == eos_id:
                    break
                
                generated_ids.append(next_token.item())
                input_ids = torch.cat([input_ids, next_token.view(1, 1)], dim=1)
        
        # Decode
        generated_text = tokenizer.decode(generated_ids, skip_special=True)
        
        # Calculate metrics on token IDs
        rep_2gram_tokens, num_bigrams = calculate_repetition_metrics_token_ids(generated_ids, 2)
        rep_3gram_tokens, num_trigrams = calculate_repetition_metrics_token_ids(generated_ids, 3)
        
        # Calculate metrics on decoded text
        rep_2gram_text = calculate_repetition_metrics_text(generated_text, 2)
        rep_3gram_text = calculate_repetition_metrics_text(generated_text, 3)
        
        # Calculate diversity metrics
        distinct_2 = calculate_distinct_n(generated_text, 2)
        distinct_3 = calculate_distinct_n(generated_text, 3)
        
        # Calculate entropy and max probability
        if all_logits:
            all_logits_tensor = torch.stack(all_logits)
            entropy_mean = calculate_entropy_from_logits(all_logits_tensor)
            max_prob_mean = calculate_max_probability(all_logits_tensor)
        else:
            entropy_mean = 0.0
            max_prob_mean = 0.0
        
        # Calculate other metrics
        unique_ratio = len(set(generated_ids)) / len(generated_ids) if generated_ids else 0
        space_pct = generated_text.count(' ') / len(generated_text) if generated_text else 0
        valid_utf8 = 1.0  # Assume valid for now
        generated_length = len(generated_ids)
        
        results.append({
            "prompt": prompt,
            "output": generated_text,
            "generated_ids": generated_ids,
            "generated_length": generated_length,
            "repeated_2gram_rate_tokens": rep_2gram_tokens,
            "repeated_3gram_rate_tokens": rep_3gram_tokens,
            "repeated_2gram_rate_text": rep_2gram_text,
            "repeated_3gram_rate_text": rep_3gram_text,
            "unique_token_ratio": unique_ratio,
            "percent_space_tokens": space_pct,
            "valid_utf8_rate": valid_utf8,
            "entropy_mean": entropy_mean,
            "max_probability_mean": max_prob_mean,
            "distinct_2": distinct_2,
            "distinct_3": distinct_3,
        })
    
    return results

def calculate_approximate_heldout_perplexity(model, tokenizer, checkpoint_path):
    """Calculate approximate heldout perplexity on validation set."""
    from braille_runtime.token_storage import TokenStream, MemmapDataset
    from torch.utils.data import DataLoader
    
    device = "cpu"
    
    # Load validation token stream
    token_stream = TokenStream(
        "data/token_streams/gate2_2b181f9b307ee89a_byte_special_val.npy",
        "data/token_streams/gate2_2b181f9b307ee89a_byte_special_val.json",
    )
    dataset = MemmapDataset(token_stream, seq_len=64)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
    
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)
            
            output = model(input_ids)
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output
            
            batch_size, seq_len, vocab_size = logits.shape
            logits_flat = logits.view(-1, vocab_size)
            target_flat = target_ids.view(-1)
            
            loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.special_tokens.get("<pad>", -1))
            loss = loss_fn(logits_flat, target_flat)
            
            total_loss += loss.item() * input_ids.numel()
            total_tokens += input_ids.numel()
    
    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss)
    return perplexity

def main():
    """Main evaluation function."""
    all_results = []
    
    for config_name, checkpoint_path, tokenizer_mode, embedding_mode in CONFIGS:
        print("\n" + "=" * 80)
        print(f"Evaluating {config_name}")
        print("=" * 80)
        
        # Load model for perplexity calculation
        from braille_runtime.checkpoint import load_checkpoint
        device = "cpu"
        model, tokenizer, _ = load_checkpoint(checkpoint_path, device=device)
        model.eval()
        
        # Calculate approximate heldout perplexity
        perplexity = calculate_approximate_heldout_perplexity(model, tokenizer, checkpoint_path)
        print(f"\nApproximate heldout perplexity: {perplexity:.2f}")
        
        config_results = {
            "config": config_name,
            "tokenizer_mode": tokenizer_mode,
            "embedding_mode": embedding_mode,
            "heldout_perplexity": perplexity,
            "sampling_results": {},
        }
        
        for sampling_mode, sampling_args in SAMPLING_MODES:
            print(f"\n--- {sampling_mode} ---")
            print(f"Sampling args: {sampling_args}")
            
            results = generate_with_sampling_direct(
                config_name, checkpoint_path, tokenizer_mode, embedding_mode,
                sampling_mode, sampling_args
            )
            
            # Average metrics
            avg_results = {
                "sampling_mode": sampling_mode,
                "sampling_args": sampling_args,
                "mean_generated_length": np.mean([r["generated_length"] for r in results]),
                "repeated_2gram_rate_tokens": np.mean([r["repeated_2gram_rate_tokens"] for r in results]),
                "repeated_3gram_rate_tokens": np.mean([r["repeated_3gram_rate_tokens"] for r in results]),
                "repeated_2gram_rate_text": np.mean([r["repeated_2gram_rate_text"] for r in results]),
                "repeated_3gram_rate_text": np.mean([r["repeated_3gram_rate_text"] for r in results]),
                "unique_token_ratio": np.mean([r["unique_token_ratio"] for r in results]),
                "percent_space_tokens": np.mean([r["percent_space_tokens"] for r in results]),
                "valid_utf8_rate": np.mean([r["valid_utf8_rate"] for r in results]),
                "entropy_mean": np.mean([r["entropy_mean"] for r in results]),
                "max_probability_mean": np.mean([r["max_probability_mean"] for r in results]),
                "distinct_2": np.mean([r["distinct_2"] for r in results]),
                "distinct_3": np.mean([r["distinct_3"] for r in results]),
                "samples": results[:5],  # Keep first 5 samples
            }
            
            config_results["sampling_results"][sampling_mode] = avg_results
            
            # Print metrics
            print(f"  Mean generated length: {avg_results['mean_generated_length']:.1f}")
            print(f"  Repeated 2-gram (tokens): {avg_results['repeated_2gram_rate_tokens']:.3f}")
            print(f"  Repeated 3-gram (tokens): {avg_results['repeated_3gram_rate_tokens']:.3f}")
            print(f"  Repeated 2-gram (text): {avg_results['repeated_2gram_rate_text']:.3f}")
            print(f"  Repeated 3-gram (text): {avg_results['repeated_3gram_rate_text']:.3f}")
            print(f"  Unique token ratio: {avg_results['unique_token_ratio']:.3f}")
            print(f"  Distinct-2: {avg_results['distinct_2']:.3f}")
            print(f"  Distinct-3: {avg_results['distinct_3']:.3f}")
            print(f"  Entropy mean: {avg_results['entropy_mean']:.3f}")
            print(f"  Max probability mean: {avg_results['max_probability_mean']:.3f}")
            
            # Print 5 samples
            print("\n  Samples:")
            for i, sample in enumerate(results[:5]):
                print(f"    [{i+1}] {sample['prompt'][:30]}... -> {sample['output'][:80]}...")
        
        all_results.append(config_results)
    
    # Save results
    with open("runs/gate2b/gate2d_sampler_quality.json", "w") as f:
        json.dump(all_results, f, indent=2)
    
    print("\n\nSaved results to runs/gate2b/gate2d_sampler_quality.json")

if __name__ == "__main__":
    main()
