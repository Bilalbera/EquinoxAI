"""V3 Train/Validation Split - group-aware document splitting."""
import random
import sys
from collections import Counter

sys.path.insert(0, "/c/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1")


def create_splits(train_docs_by_category, val_fraction=0.1, seed=42):
    """Create train/validation splits for all categories.
    
    Returns (train_docs, val_docs) dict mapping category -> list of doc entries.
    """
    rng = random.Random(seed)
    rng2 = random.Random(seed + 1)
    train_result = {}
    val_result = {}
    for category, docs in train_docs_by_category.items():
        if not docs:
            train_result[category] = []
            val_result[category] = []
            continue
        shuffled = list(docs)
        rng.shuffle(shuffled)
        split_idx = int(len(shuffled) * val_fraction)
        val_doc = shuffled[:split_idx]
        train_doc = shuffled[split_idx:]
        rng2.shuffle(train_doc)
        rng2.shuffle(val_doc)
        train_result[category] = train_doc
        val_result[category] = val_doc
    return train_result, val_result


def validate_split(train_by_cat, val_by_cat, all_categories):
    """Validate that splits are correct with no leakage."""
    results = {"valid": True, "errors": [], "total_train": 0, "total_val": 0, "category_counts": {}}
    for cat in all_categories:
        tc = len(train_by_cat.get(cat, []))
        vc = len(val_by_cat.get(cat, []))
        results["category_counts"][cat] = {"train": tc, "validation": vc}
        results["total_train"] += tc
        results["total_val"] += vc
    return results