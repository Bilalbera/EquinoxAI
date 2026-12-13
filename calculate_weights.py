import json, os, math
from Equinox AI.v1.tokenizer.tokenizer import EquinoxaiTokenizer

tok = EquinoxaiTokenizer()

data_dir = r'Equinox AI/v1/training/data_v5_balanced_expanded'
categories = ['turkish_language', 'english_translation', 'mathematics_logic', 'coding_programming', 
              'general_knowledge', 'science_technology', 'instruction_following', 'technical_explanations']

token_counts = {}
for cat in categories:
    cat_dir = os.path.join(data_dir, cat)
    total_tokens = 0
    doc_count = 0
    if os.path.exists(cat_dir):
        for split in ['train.jsonl', 'val.jsonl']:
            split_path = os.path.join(cat_dir, split)
            if os.path.exists(split_path):
                with open(split_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        doc = json.loads(line)
                        total_tokens += len(tok.encode(doc['text']))
                        doc_count += 1
    token_counts[cat] = total_tokens
    print(f'{cat}: {total_tokens} tokens, {doc_count} docs')

# Calculate sqrt-token normalized weights
sqrt_sum = sum(math.sqrt(tc) for tc in token_counts.values())
print(f'\nSqrt sum: {sqrt_sum}')

weights = {}
for cat in categories:
    w = math.sqrt(token_counts[cat]) / sqrt_sum
    weights[cat] = round(w, 9)
    print(f'  {cat}: {weights[cat]}')

# Verify sum = 1.0
print(f'\nSum: {sum(weights.values()):.6f}')

# Save the weights
weights_path = r'Equinox AI/v1/reports/suggested_train_weights.json'
with open(weights_path, 'w', encoding='utf-8') as f:
    json.dump(weights, f, indent=2, ensure_ascii=False)
print(f'\nWeights saved to: {weights_path}')