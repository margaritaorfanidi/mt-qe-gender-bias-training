from pathlib import Path
import os


# ============================================================
# Project
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================
# Data
# ============================================================

DATA_DIR = PROJECT_ROOT / "data" / "train_data" / "Gambit+"

# Gambit+ as downloaded from Hugging Face, without scores
GAMBIT_PLUS_FILE = DATA_DIR / "gambit_plus.parquet"

BASELINE_SCORES_DIR = DATA_DIR / "baseline_scores"

GENDERED_SCORES_DIR = DATA_DIR / "gendered_scores"

# English sources with they/them/their, split into chunks for the LLM rewriting
THEY_SOURCES_DIR = DATA_DIR / "they_sources"

# The LLM output: the they-sources rewritten as female / male (made outside this project)
REWRITTEN_DIR = THEY_SOURCES_DIR / "rewritten"

# Gambit+ gendered sources (neutral / female / male) with the en-* translations, without scores
GAMBIT_PLUS_GENDERED_FILE = DATA_DIR / "gambit_plus_gendered.parquet"

BASELINE_FILE = BASELINE_SCORES_DIR / "gambit_all_sources_all_targets_cometkiwi.parquet"

GENDERED_FILE = GENDERED_SCORES_DIR / "gambit_plus_gendered_en_source_all_targets_cometkiwi.parquet"

SPLIT_FILE = DATA_DIR / "split_ids.csv"

SPLITS_DIR = DATA_DIR / "splits"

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