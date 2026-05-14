#!/usr/bin/env python3
"""Test generation with different max_new_tokens and collect repetition metrics using CLI."""

import subprocess

# Configurations
CONFIGS = [
    ("byte_lookup", "runs/gate2_extended/byte_lookup/checkpoints/checkpoint_step_2000.pt"),
    ("braille_cell_lookup", "runs/gate2_extended/braille_cell_lookup/checkpoints/checkpoint_step_2000.pt"),
    ("braille_cell_structured", "runs/gate2_extended/braille_cell_structured/checkpoints/checkpoint_step_2000.pt"),
]

# Test prompts
PROMPTS = ["hello", "once upon a time", "the little girl"]

# Max new tokens to test
MAX_NEW_TOKENS = [10, 25, 50, 100]

print("Testing greedy generation with different max_new_tokens:\n")

for config_name, checkpoint_path in CONFIGS:
    for max_tokens in MAX_NEW_TOKENS:
        for prompt in PROMPTS:
            # Run generation with CLI
            cmd = [
                "/home/owner/braille-runtime/venv/bin/python3", "-m", "braille_runtime.cli", "generate",
                "--checkpoint", checkpoint_path,
                "--prompt", prompt,
                "--max-new-tokens", str(max_tokens),
                "--temperature", "0",
            ]
            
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
            
            # Calculate simple repetition metrics
            if output:
                # Count repeated characters
                repeated_chars = sum(1 for i, c in enumerate(output) if i > 0 and c == output[i-1])
                repeated_char_rate = repeated_chars / len(output) if output else 0
                
                # Count repeated bigrams (check if same bigram appears multiple times in output)
                bigrams = [output[i:i+2] for i in range(len(output)-1)]
                bigram_counts = {}
                for bg in bigrams:
                    bigram_counts[bg] = bigram_counts.get(bg, 0) + 1
                # A bigram is repeated if it appears more than once
                repeated_bigram_instances = sum(count - 1 for count in bigram_counts.values() if count > 1)
                repeated_bigram_rate = repeated_bigram_instances / len(bigrams) if bigrams else 0
                
                # Find most frequent bigram
                most_frequent_bigram = max(bigram_counts.items(), key=lambda x: x[1]) if bigram_counts else ("", 0)
                
                print(f"{config_name} max_tokens={max_tokens} prompt='{prompt}'")
                print(f"  Output: {output}")
                print(f"  Repeated char rate: {repeated_char_rate:.3f}")
                print(f"  Repeated bigram rate: {repeated_bigram_rate:.3f}")
                print(f"  Most frequent bigram: '{most_frequent_bigram[0]}' (count: {most_frequent_bigram[1]})")
                print()
