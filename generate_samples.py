#!/usr/bin/env python3
"""Generate samples for all configurations and evaluation prompts."""

import json
import subprocess

# Evaluation prompts
PROMPTS = [
    "hello",
    "once upon a time",
    "the little girl",
    "machine learning",
    "data science",
    "the dog",
    "the king",
    "in the forest",
]

# Configurations
CONFIGS = [
    ("byte_lookup", "runs/gate2/byte_lookup.pt"),
    ("braille_cell_lookup", "runs/gate2/braille_cell_lookup_fixed.pt"),
    ("braille_cell_structured", "runs/gate2/braille_cell_structured_fixed.pt"),
]

# Temperatures
TEMPERATURES = [0, 0.7]

for config_name, checkpoint_path in CONFIGS:
    for temp in TEMPERATURES:
        samples = []
        
        for prompt in PROMPTS:
            # Run generation
            cmd = [
                "/home/owner/braille-runtime/venv/bin/python3", "-m", "braille_runtime.cli", "generate",
                "--checkpoint", checkpoint_path,
                "--prompt", prompt,
                "--max-new-tokens", "50",
                "--temperature", str(temp),
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd="/home/owner/braille-runtime",
                env={"CUDA_VISIBLE_DEVICES": ""},
            )
            
            # Extract output from result
            output_lines = result.stdout.split("\n")
            output = ""
            found_marker = False
            for i, line in enumerate(output_lines):
                if "Generated output:" in line:
                    found_marker = True
                    # Output is on the next non-empty line
                    for j in range(i+1, len(output_lines)):
                        if output_lines[j].strip() and not output_lines[j].startswith("="):
                            output = output_lines[j].strip()
                            break
                    break
            
            # If parsing failed, use stderr for debugging
            if not output:
                print(f"DEBUG: stdout: {result.stdout[:500]}")
                print(f"DEBUG: stderr: {result.stderr[:500]}")
            
            samples.append({
                "config": config_name,
                "temperature": temp,
                "prompt": prompt,
                "output": output,
            })
            
            print(f"{config_name} temp={temp} prompt='{prompt}': {output}")
        
        # Save to JSONL
        output_file = f"runs/gate2/{config_name}_samples_temp{temp}.jsonl"
        with open(output_file, "w") as f:
            for sample in samples:
                f.write(json.dumps(sample) + "\n")
        
        print(f"Saved {len(samples)} samples to {output_file}")
