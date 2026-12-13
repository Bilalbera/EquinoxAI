#!/usr/bin/env python3
"""Fix the manifest format for CategoryDataset.from_json compatibility."""
import json
from pathlib import Path

manifest_path = Path('training/dataset_v5_final.json')
with open(manifest_path, 'r', encoding='utf-8-sig') as f:
    data = json.load(f)

# The dataset code from_json expects categories.<name>.documents = [{path, title, document_count, source, license, origin, verification}, ...]
# Build new categories format from JSONL files - use just filename (relative to manifest dir)
categories_new = {}
DATA_DIR = Path('training/data_v5_final')

for cat_name, cat_info in data['categories'].items():
    jsonl_path = DATA_DIR / f'{cat_name}.jsonl'
    if not jsonl_path.exists():
        print(f"WARNING: {jsonl_path} not found, skipping {cat_name}")
        continue
    
    with open(jsonl_path, 'r', encoding='utf-8-sig') as f:
        docs_list = [json.loads(line) for line in f if line.strip()]
    
    doc_entries = []
    for i, doc in enumerate(docs_list):
        doc_id = doc.get('id', f'{cat_name}_{i}')
        # Use just the filename - dataset code will resolve against manifest_dir
        entry = {
            'path': f'data_v5_final/{cat_name}.jsonl',
            'title': f'{cat_name} doc {doc_id}',
            'document_count': 1,
            'source': doc.get('source', 'unknown'),
            'license': doc.get('license', 'unknown'),
            'origin': doc.get('origin', 'unknown'),
            'verification': doc.get('verification', 'unknown'),
        }
        doc_entries.append(entry)
    
    categories_new[cat_name] = {
        'documents': doc_entries,
        'files': [],
    }

# Build new manifest
new_manifest = {
    'schema_version': 2,
    'dataset_version': '5.0-final',
    'description': 'EquinoxAI V5 final merged dataset (clean + expansion; separate from clean; no training started)',
    'seed': 20261208,
    'collected_at': '2026-12-09',
    'categories': categories_new,
    'total_actual_documents': sum(len(cat['documents']) for cat in categories_new.values()),
    'total_train_documents': data['total_train_documents'],
    'total_validation_documents': data['total_validation_documents'],
    'total_tokens': sum(cat_info.get('total_tokens', 0) for cat_info in data['categories'].values()),
}

# Write new manifest
with open(manifest_path, 'w', encoding='utf-8-sig') as f:
    json.dump(new_manifest, f, ensure_ascii=False, indent=2)

print(f'Wrote new manifest with {len(categories_new)} categories')
print(f'Total docs: {new_manifest["total_actual_documents"]}')
print(f'Train: {data["total_train_documents"]}, Val: {data["total_validation_documents"]}')