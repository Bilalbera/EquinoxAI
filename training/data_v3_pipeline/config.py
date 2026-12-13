"""V3 Pipeline Configuration - EquinoxAI 1.0"""
import sys
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
V3_OUTPUT_DIR = PROJECT_ROOT / "training" / "data_v3"
V3_PIPELINE_DIR = PROJECT_ROOT / "training" / "data_v3_pipeline"

# V3 Category targets: 8 categories, 1M total
CATEGORY_TARGETS = {
    "turkish_chat": 150000,
    "general_knowledge": 130000,
    "math_logic": 120000,
    "python_programming": 150000,
    "science_technology": 120000,
    "instruction_following": 130000,
    "english_translation": 80000,
    "technical_explanations": 120000,
}

TOTAL_TARGET = 1000000

# File size requirements
MIN_FILE_SIZE_BYTES = 100 * 1024  # 100 KB minimum per JSONL file

# Quality thresholds
MIN_TOKEN_COUNT = 5
MIN_CHAR_COUNT = 10
NEAR_DUPLICATE_THRESHOLD = 0.85

# Seed for reproducibility
SEED = 42

# Resume state file
RESUME_STATE_FILE = V3_PIPELINE_DIR / "resume_state.json"

# Categories list
CATEGORIES = [
    "turkish_chat", "general_knowledge", "math_logic",
    "python_programming", "science_technology", "instruction_following",
    "english_translation", "technical_explanations"
]

# Test modes
TEST_100_DOCS = 100
TEST_1000_DOCS = 1000


def get_category_targets():
    return dict(CATEGORY_TARGETS)


def get_total_target():
    return TOTAL_TARGET