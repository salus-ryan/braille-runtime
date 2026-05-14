#!/usr/bin/env python3
"""Sampler grid evaluation for Gate 2C."""

import json
import subprocess
import numpy as np
from collections import Counter

# Configurations
CONFIGS = [
    ("byte_lookup", "runs/gate2b/byte_lookup/checkpoints/checkpoint_step_2000.pt"),
    ("braille_cell_lookup", "runs/gate2b/braille_cell_lookup/checkpoints/checkpoint_step_2000.pt"),
    ("braille_cell_structured", "runs/gate2b/braille_cell_structured/checkpoints/checkpoint_step_2000.pt"),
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

PROMPTS = ["hello", "once upon a time", "the little girl"]
MAX_TOKENS = 100

def calculate_repetition_metrics(text, n):
    """Calculate n-gram repetition metrics."""
    if len(text) < n:
        return 0.0
    
    ngrams = [text[i:i+n] for i in range(len(text)-n+1)]
    ngram_counts = Counter(ngrams)
    repeated_instances = sum(count - 1 for count in ngram_counts.values() if count > 1)
    repetition_rate = repeated_instances / len(ngrams) if ngrams else 0
    return repetition_rate

def generate_with_sampling(config_name, checkpoint_path, sampling_mode, sampling_args):
    """Generate samples with specific sampling parameters."""
    results = []
    
    for prompt in PROMPTS:
        cmd = [
            "/home/owner/braille-runtime/venv/bin/python3", "-m", "braille_runtime.cli", "generate",
            "--checkpoint", checkpoint_path,
            "--prompt", prompt,
            "--max-new-tokens", str(MAX_TOKENS),
        ]
        
        # Add sampling arguments
        for key, value in sampling_args.items():
            cmd.extend([f"--{key}", value])
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd="/home/owner/braille-runtime",
            env={"CUDA_VISIBLE_DEVICES": ""},
        )
        
        # Extract output
        output_lines = result.stdout.split("\n")
        output = ""
        for i, line in enumerate(output_lines):
            if "Generated output:" in line:
                for j in range(i+1, len(output_lines)):
                    if output_lines[j].strip() and not output_lines[j].startswith("="):
                        output = output_lines[j].strip()
                        break
                break
        
        # Calculate metrics
        rep_2gram = calculate_repetition_metrics(output, 2)
        rep_3gram = calculate_repetition_metrics(output, 3)
        unique_ratio = len(set(output)) / len(output) if output else 0
        space_pct = output.count(' ') / len(output) if output else 0
        valid_utf8 = 1.0  # Assume valid for now
        
        results.append({
            "prompt": prompt,
            "output": output,
            "repeated_2gram_rate": rep_2gram,
            "repeated_3gram_rate": rep_3gram,
            "unique_token_ratio": unique_ratio,
            "percent_space_tokens": space_pct,
            "valid_utf8_rate": valid_utf8,
            "entropy_mean": 0.0,  # Would need logits
            "max_probability_mean": 0.0,  # Would need logits
        })
    
    # Average metrics across prompts
    avg_results = {
        "sampling_mode": sampling_mode,
        "repeated_2gram_rate": np.mean([r["repeated_2gram_rate"] for r in results]),
        "repeated_3gram_rate": np.mean([r["repeated_3gram_rate"] for r in results]),
        "unique_token_ratio": np.mean([r["unique_token_ratio"] for r in results]),
        "percent_space_tokens": np.mean([r["percent_space_tokens"] for r in results]),
        "valid_utf8_rate": np.mean([r["valid_utf8_rate"] for r in results]),
        "entropy_mean": 0.0,
        "max_probability_mean": 0.0,
        "samples": results,
    }
    
    return avg_results

def main():
    """Main evaluation function."""
    all_results = []
    
    for config_name, checkpoint_path in CONFIGS:
        print(f"\nEvaluating {config_name}...")
        
        config_results = {
            "config": config_name,
            "checkpoint": checkpoint_path,
            "sampling_results": {},
        }
        
        for sampling_mode, sampling_args in SAMPLING_MODES:
            print(f"  {sampling_mode}...", end=" ")
            results = generate_with_sampling(config_name, checkpoint_path, sampling_mode, sampling_args)
            config_results["sampling_results"][sampling_mode] = results
            print(f"rep_2gram={results['repeated_2gram_rate']:.3f}")
        
        all_results.append(config_results)
    
    # Save results
    with open("runs/gate2b/sampler_grid_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    
    # Print summary table
    print("\n" + "=" * 140)
    print("Sampler Grid Results (repeated_2gram_rate @ 100 tokens)")
    print("=" * 140)
    print(f"{'Variant':<30} {'Greedy':<12} {'Temp0.7':<12} {'Temp0.9':<12} {'TopK40':<12} {'TopP0.9':<12} {'Rep1.1':<12} {'Rep1.2':<12} {'NoRep2':<12}")
    print("-" * 140)
    for r in all_results:
        row = [r["config"]]
        for mode in ["greedy", "temp_0.7", "temp_0.9", "top_k_40", "top_p_0.9", "rep_penalty_1.1", "rep_penalty_1.2", "no_repeat_2gram"]:
            rep_rate = r["sampling_results"][mode]["repeated_2gram_rate"]
            row.append(f"{rep_rate:.3f}")
        print(" ".join(f"{x:<12}" for x in row))
    print("=" * 140)
    
    print("\nSaved results to runs/gate2b/sampler_grid_results.json")

if __name__ == "__main__":
    main()
