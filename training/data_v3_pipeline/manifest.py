"""V3 Manifest Module - creates and validates dataset manifest."""
import json
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, "/c/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1")


def compute_sha256(filepath):
    """Compute SHA256 hash of a file."""
    if not filepath.is_file():
        return ""
    digest = hashlib.sha256()
    with filepath.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_file_size(filepath):
    """Get file size in bytes."""
    if not filepath.is_file():
        return 0
    return filepath.stat().st_size


def create_manifest(category_files, category_targets, train_counts, val_counts,
                   token_counts, seed=42, schema_version=3):
    """Create V3 dataset manifest."""
    project_root = Path.cwd()
    manifest = {
        "schema_version": schema_version,
        "dataset_version": "3.0",
        "total_target_documents": sum(category_targets.values()),
        "categories": {},
        "seed": seed,
        "validation_fraction": 0.1,
        "train_fraction": 0.9,
        "source": "EquinoxAI 1.0 v3 synthetic production",
        "license": "Project internal content",
    }
    total_actual = 0
    for category, filepath in category_files.items():
        target = category_targets.get(category, 0)
        tc = train_counts.get(category, 0)
        vc = val_counts.get(category, 0)
        actual_docs = tc + vc
        total_actual += actual_docs
        try:
            rel_path = filepath.relative_to(project_root).as_posix()
        except ValueError:
            rel_path = str(filepath)
        manifest["categories"][category] = {
            "target_documents": target,
            "actual_documents": actual_docs,
            "train_documents": tc,
            "validation_documents": vc,
            "files": [rel_path],
            "file_size_bytes": get_file_size(filepath),
            "file_size_kb": round(get_file_size(filepath) / 1024, 2),
            "total_tokens": token_counts.get(category, 0),
            "sha256": compute_sha256(filepath),
            "target_score_percent": 90,
            "sampling_weight": 1.0,
            "source": "EquinoxAI proje ici ozgun icerik (v3)",
            "license": "Proje ici ozgun icerik",
            "source_type": "synthetic_verified",
        }
    manifest["total_actual_documents"] = total_actual
    manifest["total_train_documents"] = sum(train_counts.values())
    manifest["total_validation_documents"] = sum(val_counts.values())
    manifest["total_tokens"] = sum(token_counts.values())
    manifest["total_size_bytes"] = sum(get_file_size(fp) for fp in category_files.values())
    manifest["total_size_kb"] = round(manifest["total_size_bytes"] / 1024, 2)
    return manifest


def validate_manifest(manifest, category_files):
    """Validate manifest against files on disk."""
    results = {"valid": True, "errors": [], "warnings": [], "category_checks": {}}
    total_actual = manifest.get("total_actual_documents", 0)
    calculated = sum(manifest["categories"][c].get("actual_documents", 0) for c in manifest["categories"])
    if total_actual != calculated:
        results["errors"].append("Total actual documents mismatch")
        results["valid"] = False
    for category, cat_info in manifest.get("categories", {}).items():
        fp = category_files.get(category)
        checks = {"file_exists": True, "size_match": True, "count_match": True, "sha256_match": True}
        if fp is None or not fp.is_file():
            checks["file_exists"] = False
            results["errors"].append(f"Category {category}: file not found")
            results["valid"] = False
            results["category_checks"][category] = checks
            continue
        actual_size = get_file_size(fp)
        ms = cat_info.get("file_size_bytes", 0)
        if actual_size != ms:
            checks["size_match"] = False
            results["warnings"].append(f"Category {category}: size mismatch")
        actual_sha = compute_sha256(fp)
        ms2 = cat_info.get("sha256", "")
        if actual_sha != ms2:
            checks["sha256_match"] = False
            results["errors"].append(f"Category {category}: SHA256 mismatch")
            results["valid"] = False
        ad = 0
        try:
            with fp.open("r", encoding="utf-8-sig") as f:
                ad = sum(1 for line in f if line.strip())
        except Exception:
            pass
        if ad != cat_info.get("actual_documents", 0):
            checks["count_match"] = False
            results["warnings"].append(f"Category {category}: count mismatch")
        results["category_checks"][category] = checks
    return results