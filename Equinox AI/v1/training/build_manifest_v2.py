#!/usr/bin/env python3
"""Build the correct-format manifest for the final merged dataset.

The from_json expects: categories.<name>.documents = [{path, ...}, ...]
"""
import json
from pathlib import Path

ROOT = Path(r'Equinox AI\v1\training')
DATA_DIR = ROOT / 'data_v5_final'
MANIFEST_PATH = ROOT / 'dataset_v5_final.json'

# Read the per-category token/docs info from the manifest we already have
high_level = json.loads(MANIFEST_PATH.read_text(encoding='utf-8-sig'))
print('Read high-level manifest with categories:', list(high_level['categories'].keys()))

# Build the correct format: categories.<name>.documents = [{path, ...}, ...]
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
    
    # Build document entries with path pointing to the JSONL file
    doc_entries = []
    for i, doc in enumerate(docs_list):
        doc_id = doc.get('id', f'{cat_name}_{i}')
        source = doc.get('source', 'unknown')
        license_val = doc.get('license', 'unknown')
        origin = doc.get('origin', 'unknown')
        verification = doc.get('verification', 'unknown')
        
        entry = {
            'path': str(jsonl_path),  # path to the JSONL file
            'title': f'{cat_name} doc {doc_id}',
            'document_count': 1,
            'source': source,
            'license': license_val,
            'origin': origin,
            'verification': verification,
        }
        doc_entries.append(entry)
    
    categories_new[cat_name] = {
        'documents': doc_entries,
        'files': [],
    }
    
    total_docs += len(docs_list)
    # Use total_tokens from high-level info
    total_tokens += cat_info.get('total_tokens', 0)
    print(f'  {cat_name}: {len(docs_list)} docs loaded')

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