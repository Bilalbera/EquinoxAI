#!/usr/bin/env python3
"""Build the correct-format manifest for the final merged dataset."""

import json
from pathlib import Path

ROOT = Path('Equinox AI/v1/training')
DATA_DIR = ROOT / 'data_v5_final'
MANIFEST_PATH = ROOT / 'dataset_v5_final.json'

# Read the per-category token/docs info from the manifest we already have
high_level = json.loads(MANIFEST_PATH.read_text(encoding='utf-8-sig'))
print('Read high-level manifest with categories:', list(high_level['categories'].keys()))

# Build the correct format: categories.<name>.documents = [{path, title, document_count, ...}, ...]
categories_new = {}
total_docs = 0
total_tokens = 0

for cat_name, cat_info in high_level['categories'].items():
    jsonl_path = DATA_DIR / f'{cat_name}.jsonl'
    if not jsonl_path.is_file():
        print(f'WARNING: {jsonl_path} not found, skipping {cat_name}')
        continue
    
    with open(jsonl_path, 'r', encoding='utf-8-sig') as f:
        docs_list = [json.loads(line) for line in f if line.strip()]
    
    doc_entries = []
    for doc in docs_list:
        # Each doc in JSONL has: id, text, category, split, split_group, tokens, source, license, origin, verification, collected_at
        # We need: path, title, document_count, source, license, origin, verification
        # The path should point to the JSONL file, but since these are already the final data,
        # we use the doc id as a reference or the source path
        doc_id = doc.get('id', '')
        source = doc.get('source', 'unknown')
        license_val = doc.get('license', 'unknown')
        origin = doc.get('origin', 'unknown')
        verification = doc.get('verification', 'unknown')
        
        # Use a descriptive title based on category and id
        title = f'{cat_name} doc {doc_id[:8]}'
        
        entry = {
            'path': f'data_v5_final/{cat_name}.jsonl',  # reference to the JSONL
            'title': title,
            'document_count': 1,  # each JSONL line is one document
            'source': source,
            'license': license_val,
            'origin': origin,
            'verification': verification,
        }
        doc_entries.append(entry)
    
    categories_new[cat_name] = {
        'documents': doc_entries,
        'files': [],  # empty since we reference the JSONL
    }
    
    total_docs += cat_info['total_docs']
    total_tokens += cat_info['total_tokens']
    print(f'  {cat_name}: {len(docs_list)} docs, {cat_info["total_docs"]} total docs, {cat_info["total_tokens"]} total tokens')

# Build the full manifest in the expected format
manifest = {
    'schema_version': 2,
    'dataset_version': '5.0-final',
    'description': 'EquinoxAI V5 final merged dataset (clean + expansion; separate from clean; no training started)',
    'seed': 20261208,
    'collected_at': '2026-12-09',
    'categories': categories_new,
    'total_actual_documents': total_docs,
    'total_train_documents': high_level['total_train_documents'],
    'total_validation_documents': high_level['total_validation_documents'],
    'total_tokens': total_tokens,
}

MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8-sig')
print(f'\nWrote manifest to {MANIFEST_PATH}')
print(f'Total documents: {total_docs}')
print(f'Total train docs: {high_level["total_train_documents"]}')
print(f'Total val docs: {high_level["total_validation_documents"]}')
print(f'Total tokens: {total_tokens}')