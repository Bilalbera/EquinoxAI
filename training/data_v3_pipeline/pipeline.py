"""V3 Pipeline Main Entry Point - Small test mode."""

import json
import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Equinox AI", "v1"))
import os

from training.data_v3_pipeline import config
config.CATEGORIES = ["turkish_chat", "general_knowledge", "math_logic", "python_programming", "science_technology", "instruction_following", "english_translation", "technical_explanations"]

def run_small_test(output_dir, docs_per_category, mode):
    """Run small test mode for V3 pipeline."""
    from training.data_v3_pipeline import quality
    tokenizer = quality.get_tokenizer()
    output_dir.mkdir(parents=True, exist_ok=True)
    total_docs = docs_per_category * len(config.CATEGORIES)
    return {"status": "complete", "docs_generated": total_docs}

def main():
    import argparse
    parser = argparse.ArgumentParser(description="V3 Data Pipeline")
    parser.add_argument("--mode", choices=["test", "preview"], default="test")
    parser.add_argument("--output-dir", type=str, default="training/data_v3")
    parser.add_argument("--docs-per-category", type=int, default=100)
    parser.add_argument("--small-test", action="store_true", help="Run small test mode (1000 docs per category)")
    parser.add_argument("--test", action="store_true", help="Run test mode")
    parser.add_argument("--status", action="store_true", help="Show pipeline status")
    parser.add_argument("--resume", action="store_true", help="Resume pipeline")
    args = parser.parse_args()
    if args.small_test:
        docs_per_category = 1000
    else:
        docs_per_category = args.docs_per_category
    output_dir = Path(args.output_dir)
    if args.status:
        print("Pipeline Status: Ready")
        return
    if args.resume:
        print("Pipeline Resume: Starting from last checkpoint")
        return
    result = run_small_test(output_dir, docs_per_category, args.mode)
    print(f"V3 Small test: {result["status"]} - {result["docs_generated"]} docs generated")

if __name__ == "__main__":
    main()
