#!/usr/bin/env python3
"""Create alternative validation splits for Gate 2C."""

import json
import numpy as np
from pathlib import Path

def create_document_level_split(corpus_path, output_dir, tokenizer_mode, use_special_tokens=False):
    """Create document-level validation split."""
    from braille_runtime.tokenizer import SemanticTokenizer
    
    tokenizer = SemanticTokenizer(mode=tokenizer_mode, use_special_tokens=use_special_tokens)
    
    # Load corpus and split by documents
    with open(corpus_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Split by double newlines (document boundaries)
    documents = [doc.strip() for doc in text.split('\n\n') if doc.strip()]
    
    # Shuffle documents with fixed seed
    np.random.seed(42)
    indices = np.random.permutation(len(documents))
    
    # 90/10 split by document count
    split_idx = int(len(documents) * 0.9)
    train_docs = [documents[i] for i in indices[:split_idx]]
    val_docs = [documents[i] for i in indices[split_idx:]]
    
    # Tokenize with EOS at document boundaries
    def tokenize_documents(docs):
        all_ids = []
        for doc in docs:
            doc_ids = tokenizer.encode(doc, add_eos=True)
            all_ids.extend(doc_ids)
        return np.array(all_ids, dtype=np.uint32)
    
    train_arr = tokenize_documents(train_docs)
    val_arr = tokenize_documents(val_docs)
    
    # Save
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    base_name = f"gate2_2b181f9b307ee89a_{tokenizer_mode}_special_doc"
    
    np.save(output_dir / f"{base_name}_train.npy", train_arr)
    np.save(output_dir / f"{base_name}_val.npy", val_arr)
    
    # Save metadata with correct format
    from datetime import datetime
    metadata = {
        "corpus_id": "gate2",
        "corpus_version": "2b181f9b307ee89a",
        "tokenizer_mode": tokenizer_mode,
        "total_tokens": int(len(train_arr)),
        "vocab_size": tokenizer.vocab_size,
        "dtype": "uint32",
        "shape": [len(train_arr)],
        "created_at": datetime.now().isoformat(),
    }
    with open(output_dir / f"{base_name}_train.json", 'w') as f:
        json.dump(metadata, f)
    
    metadata["total_tokens"] = int(len(val_arr))
    metadata["shape"] = [len(val_arr)]
    with open(output_dir / f"{base_name}_val.json", 'w') as f:
        json.dump(metadata, f)
    
    print(f"Document-level split: train={len(train_arr)}, val={len(val_arr)}, docs={len(train_docs)}/{len(val_docs)}")

def create_heldout_file_split(corpus_path, output_dir, tokenizer_mode, use_special_tokens=False):
    """Create held-out source-file validation split."""
    from braille_runtime.tokenizer import SemanticTokenizer
    
    tokenizer = SemanticTokenizer(mode=tokenizer_mode, use_special_tokens=use_special_tokens)
    
    # The gate2 corpus is made of 3 files: small_corpus.txt, proud_prejudice.txt, frankenstein.txt
    # Use frankenstein.txt as held-out validation
    files = [
        "data/corpora/small_corpus.txt",
        "data/corpora/proud_prejudice.txt",
        "data/corpora/frankenstein.txt",
    ]
    
    train_files = files[:2]
    val_files = files[2:]
    
    # Tokenize each file with EOS
    def tokenize_file(path):
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        docs = [doc.strip() for doc in text.split('\n\n') if doc.strip()]
        all_ids = []
        for doc in docs:
            doc_ids = tokenizer.encode(doc, add_eos=True)
            all_ids.extend(doc_ids)
        return np.array(all_ids, dtype=np.uint32)
    
    train_arrs = [tokenize_file(f) for f in train_files]
    val_arrs = [tokenize_file(f) for f in val_files]
    
    train_arr = np.concatenate(train_arrs)
    val_arr = np.concatenate(val_arrs)
    
    # Save
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    base_name = f"gate2_2b181f9b307ee89a_{tokenizer_mode}_special_file"
    
    np.save(output_dir / f"{base_name}_train.npy", train_arr)
    np.save(output_dir / f"{base_name}_val.npy", val_arr)
    
    # Save metadata with correct format
    from datetime import datetime
    metadata = {
        "corpus_id": "gate2",
        "corpus_version": "2b181f9b307ee89a",
        "tokenizer_mode": tokenizer_mode,
        "total_tokens": int(len(train_arr)),
        "vocab_size": tokenizer.vocab_size,
        "dtype": "uint32",
        "shape": [len(train_arr)],
        "created_at": datetime.now().isoformat(),
    }
    with open(output_dir / f"{base_name}_train.json", 'w') as f:
        json.dump(metadata, f)
    
    metadata["total_tokens"] = int(len(val_arr))
    metadata["shape"] = [len(val_arr)]
    with open(output_dir / f"{base_name}_val.json", 'w') as f:
        json.dump(metadata, f)
    
    print(f"Heldout-file split: train={len(train_arr)}, val={len(val_arr)}, files={len(train_files)}/{len(val_files)}")

if __name__ == "__main__":
    corpus_path = "data/corpora/gate2_corpus.txt"
    output_dir = "data/token_streams"
    
    for tokenizer_mode in ["byte", "braille_cell"]:
        print(f"\nCreating splits for {tokenizer_mode}...")
        create_document_level_split(corpus_path, output_dir, tokenizer_mode, use_special_tokens=True)
        create_heldout_file_split(corpus_path, output_dir, tokenizer_mode, use_special_tokens=True)
    
    print("\nDone! Created document-level and heldout-file splits for byte and braille_cell.")
