VOCAB_SIZE = 248077

# Decoder-only Transformer
D_MODEL = 512
N_LAYERS = 6
N_HEADS = 8
FFN_DIM = 2048
MAX_SEQ_LEN = 1000
DROPOUT = 0.1
TIE_EMBEDDINGS = True

# Training
LEARNING_RATE = 8e-5
WEIGHT_DECAY = 0.01
FIRST_STAGE_STEPS = 10000
RESUME_STAGE_STEPS = 200
SCHEDULER_TOTAL_STEPS = 10000
TRAIN_STEPS = 10000
WARMUP_STEPS = 100
EVAL_EVERY = 100
EARLY_STOPPING_PATIENCE = 8
EOS_BOUNDARY_FRACTION = 0.75
PIN_MEMORY = True
LOG_EVERY = 10
SAVE_EVERY = 500
BENCHMARK_EVERY = 100
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 8
GRADIENT_CHECKPOINTING = True
GRAD_CLIP = 1.0

# V5: karekörek-token ağırlıkları (toplam = 1.0).
# Yalnızca train split'inde kullanılır; validation doğal dağılımını korur.
# Hesaplama: weight_i = sqrt(token_count_i) / sum(sqrt(token_count_all))
# V5 token sayları: qa_chat=1822721, general_knowledge=1351747, mathematics_logic=901394,
# coding_programming=1360477, science_technology=906728, instruction_following=901799,
# english_translation=429082, technical_explanations=1357976
# Toplam tamamı 1,0 (yaklaşık).
TRAIN_CATEGORY_WEIGHTS = {
    "qa_chat": 0.161671726,
    "general_knowledge": 0.139226429,
    "mathematics_logic": 0.113692367,
    "coding_programming": 0.139675289,
    "science_technology": 0.114028258,
    "instruction_following": 0.113717905,
    "english_translation": 0.078441181,
    "technical_explanations": 0.139546845,
}

# V5 clean (training/dataset_v5_clean.json) karekök-token ağırlıkları.
# Yalnızca train split'inde kullanılır; validation doğal dağılımını korur.
# Eski V5 ağırlıkları eski veri dağılımına aitti; bu sözlük temiz setin
# gerçek train token sayılarından hesaplandı (CategoryDataset, toplam =
# 325.250 token; tur başına EOS dahil): qa_chat=4159, general_knowledge=8456,
# mathematics_logic=263891, coding_programming=12999, science_technology=4853,
# instruction_following=17906, english_translation=9029,
# technical_explanations=3957.
# weight_i = sqrt(token_count_i) / sum(sqrt(token_count_j)); toplam = 1.0.
TRAIN_CATEGORY_WEIGHTS_V5_CLEAN = {
    "qa_chat": 0.056295600,
    "general_knowledge": 0.080271703,
    "mathematics_logic": 0.448427544,
    "coding_programming": 0.099525636,
    "science_technology": 0.060811419,
    "instruction_following": 0.116809800,
    "english_translation": 0.082946835,
    "technical_explanations": 0.054911463,
}

# V2 korpusu (training/dataset_v2.json) 8 kategori kullanır; V1 ağırlıklarındaki
# adlar (turkish_general_knowledge, english_other_languages) V2 manifestiyle
# uyuşmaz ve dataset.py bilinmeyen anahtarı reddeder. V2 ağırlıkları V2
# adlarıyla tanımlıdır; train.py --category-weights v2 ile seçilir.
# Toplam tam 1,0.
TRAIN_CATEGORY_WEIGHTS_V2 = {
    "qa_chat": 0.20,
    "instruction_following": 0.15,
    "general_knowledge": 0.13,
    "mathematics_logic": 0.12,
    "coding_programming": 0.12,
    "science_technology": 0.12,
    "technical_explanations": 0.08,
    "english_translation": 0.08,
}

VALIDATION_WINDOWS = 100
VALIDATION_EVAL_BATCHES = 1
EVAL_BATCHES = VALIDATION_WINDOWS

def konfigurasyon():
    return {
        "vocab_size": VOCAB_SIZE,
        "d_model": D_MODEL,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "ffn_dim": FFN_DIM,
        "max_seq_len": MAX_SEQ_LEN,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "tie_embeddings": TIE_EMBEDDINGS,
    }