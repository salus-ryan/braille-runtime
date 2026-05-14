#!/usr/bin/env python3
"""Generate corpus diagnostics for Gate 2B evaluation."""

import json
from collections import Counter

def analyze_corpus(corpus_path):
    """Analyze corpus and generate diagnostics."""
    with open(corpus_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    total_bytes = len(text.encode('utf-8'))
    total_chars = len(text)
    
    # Split into documents (assuming newline-separated documents)
    documents = [doc.strip() for doc in text.split('\n\n') if doc.strip()]
    doc_count = len(documents)
    avg_doc_length = sum(len(doc) for doc in documents) / doc_count if documents else 0
    
    # Byte distribution
    bytes_list = list(text.encode('utf-8'))
    byte_counter = Counter(bytes_list)
    unique_bytes = len(byte_counter)
    
    # Space and newline frequency
    space_bytes = text.count(' ')
    newline_bytes = text.count('\n')
    space_freq = space_bytes / total_chars if total_chars else 0
    newline_freq = newline_bytes / total_chars if total_chars else 0
    
    # Top 20 byte tokens
    top_20_bytes = byte_counter.most_common(20)
    
    # Bigrams
    bigrams = [bytes_list[i:i+2] for i in range(len(bytes_list)-1)]
    bigram_counter = Counter(tuple(bg) for bg in bigrams)
    top_50_bigrams = bigram_counter.most_common(50)
    
    # Trigrams
    trigrams = [bytes_list[i:i+3] for i in range(len(bytes_list)-2)]
    trigram_counter = Counter(tuple(tg) for tg in trigrams)
    top_50_trigrams = trigram_counter.most_common(50)
    
    diagnostics = {
        'total_bytes': total_bytes,
        'total_chars': total_chars,
        'document_count': doc_count,
        'average_document_length': avg_doc_length,
        'unique_byte_count': unique_bytes,
        'space_frequency': space_freq,
        'newline_frequency': newline_freq,
        'top_20_bytes': [(b, count) for b, count in top_20_bytes],
        'top_50_bigrams': [(bg, count) for bg, count in top_50_bigrams],
        'top_50_trigrams': [(tg, count) for tg, count in top_50_trigrams],
    }
    
    return diagnostics

if __name__ == '__main__':
    corpus_path = 'data/corpora/gate2_corpus.txt'
    diagnostics = analyze_corpus(corpus_path)
    
    print("Corpus Diagnostics:")
    print(f"Total bytes: {diagnostics['total_bytes']}")
    print(f"Total characters: {diagnostics['total_chars']}")
    print(f"Document count: {diagnostics['document_count']}")
    print(f"Average document length: {diagnostics['average_document_length']:.2f}")
    print(f"Unique byte count: {diagnostics['unique_byte_count']}")
    print(f"Space frequency: {diagnostics['space_frequency']:.3f}")
    print(f"Newline frequency: {diagnostics['newline_frequency']:.3f}")
    print(f"\nTop 20 bytes:")
    for byte, count in diagnostics['top_20_bytes']:
        print(f"  {byte} (0x{byte:02x}): {count}")
    
    # Save to JSON
    with open('runs/gate2/corpus_diagnostics.json', 'w') as f:
        json.dump(diagnostics, f, indent=2)
    
    print("Saved diagnostics to runs/gate2/corpus_diagnostics.json")
