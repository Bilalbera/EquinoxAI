"""V3 Dedup - exact and near duplicate detection."""
import hashlib
import re
import sys

sys.path.insert(0, "/c/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1")

NEAR_THRESHOLD = 0.85


def calc_hash(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def is_duplicate(t, seen_hashes=None):
    if seen_hashes is None:
        seen_hashes = set()
    h = calc_hash(t)
    return h in seen_hashes


def jaccard_similarity(t1, t2):
    set1 = set(re.findall(r'\b\w+\b', t1.lower()))
    set2 = set(re.findall(r'\b\w+\b', t2.lower()))
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)


def check_near_duplicate(t, seen_texts, threshold=NEAR_THRESHOLD):
    for seen in seen_texts:
        if jaccard_similarity(t, seen) >= threshold:
            return True
    return False


def dedup_list(docs, threshold=NEAR_THRESHOLD):
    unique = []
    exact_removed = 0
    near_removed = 0
    seen_hashes = set()
    for doc in docs:
        h = calc_hash(doc)
        if h in seen_hashes:
            exact_removed += 1
            continue
        is_near = False
        for u in unique:
            if jaccard_similarity(doc, u) >= threshold:
                is_near = True
                break
        if is_near:
            near_removed += 1
            continue
        seen_hashes.add(h)
        unique.append(doc)
    return unique, exact_removed, near_removed