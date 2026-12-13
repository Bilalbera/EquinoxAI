"""V3 Data Sources - project internal synthetic content."""

V3_CATEGORY_TARGETS = {
    "turkish_chat": 150000,
    "general_knowledge": 130000,
    "math_logic": 120000,
    "python_programming": 150000,
    "science_technology": 120000,
    "instruction_following": 130000,
    "english_translation": 80000,
    "technical_explanations": 120000,
}

V3_TOTAL_TARGET = 1000000


def get_category_targets():
    return dict(V3_CATEGORY_TARGETS)


def get_total_target():
    return V3_TOTAL_TARGET