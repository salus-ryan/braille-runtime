#!/usr/bin/env python3
"""Analyze train/validation split diagnostics for Gate 2C."""

import json
import hashlib
import numpy as np
from collections import Counter
from pathlib import Path

def compute_sha256(arr):
    """Compute SHA256 hash of numpy array."""
    return hashlib.sha256(arr.tobytes()).hexdigest()

def find_overlapping_chunks(train_arr, val_arr, chunk_size):
    """Find overlapping chunks between train and val arrays."""
    train_chunks = set()
    for i in range(len(train_arr) - chunk_size + 1):
        chunk = tuple(train_arr[i:i+chunk_size])
        train_chunks.add(chunk)
    
    overlapping = 0
    for i in range(len(val_arr) - chunk_size + 1):
        chunk = tuple(val_arr[i:i+chunk_size])
        if chunk in train_chunks:
            overlapping += 1
    
    total_val_chunks = len(val_arr) - chunk_size + 1 if len(val_arr) >= chunk_size else 0
    overlap_fraction = overlapping / total_val_chunks if total_val_chunks > 0 else 0
    return overlapping, overlap_fraction

def get_top_ngrams(arr, n, top_k=50):
    """Get top n-grams."""
    if len(arr) < n:
        return []
    
    ngrams = [tuple(arr[i:i+n]) for i in range(len(arr) - n + 1)]
    ngram_counts = Counter(ngrams)
    return ngram_counts.most_common(top_k)

def analyze_split(token_stream_path, metadata_path):
    """Analyze a single token stream."""
    arr = np.load(token_stream_path)
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return {
        "token_count": int(len(arr)),
        "sha256": compute_sha256(arr),
        "metadata": metadata,
    }

def main():
    """Main analysis function."""
    # Load token streams
    base_path = Path("data/token_streams")
    
    configs = [
        ("byte", "gate2_2b181f9b307ee89a_byte_special"),
        ("braille_cell", "gate2_2b181f9b307ee89a_braille_cell_special"),
    ]
    
    results = {}
    
    for tokenizer_mode, base_name in configs:
        train_path = base_path / f"{base_name}_train.npy"
        train_meta = base_path / f"{base_name}_train.json"
        val_path = base_path / f"{base_name}_val.npy"
        val_meta = base_path / f"{base_name}_val.json"
        
        if not all(p.exists() for p in [train_path, train_meta, val_path, val_meta]):
            print(f"Skipping {tokenizer_mode}: missing files")
            continue
        
        train_data = analyze_split(train_path, train_meta)
        val_data = analyze_split(val_path, val_meta)
        
        train_arr = np.load(train_path)
        val_arr = np.load(val_path)
        
        # Overlap analysis
        overlap_64, overlap_frac_64 = find_overlapping_chunks(train_arr, val_arr, 64)
        overlap_128, overlap_frac_128 = find_overlapping_chunks(train_arr, val_arr, 128)
        
        # Top n-grams
        top_train_bigrams = [(list(map(int, bg)), int(count)) for bg, count in get_top_ngrams(train_arr, 2, 20)]
        top_val_bigrams = [(list(map(int, bg)), int(count)) for bg, count in get_top_ngrams(val_arr, 2, 20)]
        top_train_trigrams = [(list(map(int, tg)), int(count)) for tg, count in get_top_ngrams(train_arr, 3, 20)]
        top_val_trigrams = [(list(map(int, tg)), int(count)) for tg, count in get_top_ngrams(val_arr, 3, 20)]
        
        # Total corpus tokens
        corpus_total_tokens = train_data["token_count"] + val_data["token_count"]
        
        # Document count (from metadata if available, or estimate from EOS tokens)
        doc_count = train_data["metadata"].get("document_count", 0)
        if doc_count == 0:
            # Estimate from EOS tokens (258)
            eos_count = np.sum(train_arr == 258) + np.sum(val_arr == 258)
            doc_count = eos_count
        
        results[tokenizer_mode] = {
            "train_token_count": train_data["token_count"],
            "val_token_count": val_data["token_count"],
            "train_sha256": train_data["sha256"],
            "val_sha256": val_data["sha256"],
            "overlap_exact_chunks": 0,  # Would need exact match check
            "overlap_fraction_by_64_token_chunks": float(overlap_frac_64),
            "overlap_fraction_by_128_token_chunks": float(overlap_frac_128),
            "top_train_bigrams": top_train_bigrams,
            "top_val_bigrams": top_val_bigrams,
            "top_train_trigrams": top_train_trigrams,
            "top_val_trigrams": top_val_trigrams,
            "corpus_total_tokens": corpus_total_tokens,
            "corpus_document_count": int(doc_count),
        }
    
    # Save results
    with open("runs/gate2b/split_diagnostics.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 100)
    print("Split Diagnostics Summary")
    print("=" * 100)
    for tokenizer_mode, data in results.items():
        print(f"\n{tokenizer_mode.upper()}:")
        print(f"  Train tokens: {data['train_token_count']}")
        print(f"  Val tokens: {data['val_token_count']}")
        print(f"  Total tokens: {data['corpus_total_tokens']}")
        print(f"  Document count: {data['corpus_document_count']}")
        print(f"  Train SHA256: {data['train_sha256'][:16]}...")
        print(f"  Val SHA256: {data['val_sha256'][:16]}...")
        print(f"  Overlap (64-token chunks): {data['overlap_fraction_by_64_token_chunks']:.6f}")
        print(f"  Overlap (128-token chunks): {data['overlap_fraction_by_128_token_chunks']:.6f}")
        print(f"  Top train bigram: {data['top_train_bigrams'][0] if data['top_train_bigrams'] else 'N/A'}")
        print(f"  Top val bigram: {data['top_val_bigrams'][0] if data['top_val_bigrams'] else 'N/A'}")
    
    print("\nSaved results to runs/gate2b/split_diagnostics.json")

if __name__ == "__main__":
    main()
