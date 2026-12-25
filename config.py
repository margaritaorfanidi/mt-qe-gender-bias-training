from pathlib import Path
import os


# ============================================================
# Project
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================
# Data
# ============================================================

GAMBIT_PLUS_DIR = PROJECT_ROOT / "data" / "train_data" / "gambit_plus"

# Gambit+ as downloaded from Hugging Face, without scores
GAMBIT_PLUS_FILE = GAMBIT_PLUS_DIR / "gambit_plus.parquet"

# English sources with they/them/their, split into chunks for the LLM rewriting
THEY_SOURCES_DIR = GAMBIT_PLUS_DIR / "they_sources"

# The LLM output: the they-sources rewritten as female / male (made outside this project)
REWRITTEN_DIR = THEY_SOURCES_DIR / "rewritten"

# Gambit+ gendered sources (neutral / female / male) with the en-* translations, without scores
GAMBIT_PLUS_GENDERED_FILE = GAMBIT_PLUS_DIR / "gambit_plus_gendered.parquet"

# Scores of the pretrained CometKiwi: one file per language pair, and the two merged files
GAMBIT_PLUS_COMETKIWI_SCORES_DIR = GAMBIT_PLUS_DIR / "gambit_plus_cometkiwi_scores"

# Gambit+ (all sources) with scores
GAMBIT_PLUS_COMETKIWI_FILE = GAMBIT_PLUS_COMETKIWI_SCORES_DIR / "gambit_plus_cometkiwi.parquet"

# Gambit+ gendered (English sources) with scores
GAMBIT_PLUS_GENDERED_COMETKIWI_FILE = GAMBIT_PLUS_COMETKIWI_SCORES_DIR / "gambit_plus_gendered_cometkiwi.parquet"

# English-only datasets in the format of the training, without split
DATASETS_DIR = GAMBIT_PLUS_DIR / "datasets"

# Dataset en_ambiguous: all English sources, score = score_mean
EN_AMBIGUOUS_FILE = DATASETS_DIR / "en_ambiguous.csv"

# Dataset en_gendered: the English sources without a gendered version + the gendered sources
EN_GENDERED_FILE = DATASETS_DIR / "en_gendered.csv"

# Dataset en_gendered_noflip: as en_gendered, but the female / male sources keep the CometKiwi scores
EN_GENDERED_NOFLIP_FILE = DATASETS_DIR / "en_gendered_noflip.csv"

# Split of the datasets by id, stratified by ISCO_ID (id, ISCO_ID, split)
SPLIT_FILE = DATASETS_DIR / "split_ids_isco.csv"

# Train / validation / test CSVs, one folder per setup (the "setup" of the training config)
SPLITS_DIR = GAMBIT_PLUS_DIR / "splits"

# Parquet files in the format of the evaluation pipeline (evaluation/)
EVALUATION_DATA_DIR = PROJECT_ROOT / "data" / "evaluation_data"

# Original repositories of the evaluation datasets, as downloaded (e.g. MLQE-PE, GATE)
EVALUATION_RAW_DIR = EVALUATION_DATA_DIR / "raw"


# ============================================================
# Models and logs
# ============================================================

MODELS_DIR = PROJECT_ROOT / "models"

PRETRAINED_DIR = MODELS_DIR / "pretrained"

FINETUNED_DIR = MODELS_DIR / "finetuned"

LOGS_DIR = PROJECT_ROOT / "logs"


# ============================================================
# Hugging Face
# ============================================================

# Everything downloaded from Hugging Face goes inside the project
HF_CACHE_DIR = PRETRAINED_DIR

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

HF_TOKEN = os.getenv("HF_TOKEN")


# ============================================================
# Languages
# ============================================================

SOURCE_LANGUAGES = (
    "en",
    "fi",
    "tr",
)

TARGET_LANGUAGES = (
    "ar",
    "cs",
    "el",
    "es",
    "fr",
    "is",
    "it",
    "pt",
    "ru",
    "sr",
    "uk",
)