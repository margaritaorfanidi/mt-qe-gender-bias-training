"""
Merge the COMET-Kiwi scores of all language pairs into one file.

--dataset baseline
    reads  BASELINE_SCORES_DIR/gambit_<src>-<tgt>_cometkiwi.parquet       (3 source x 11 target = 33 files)
    writes BASELINE_FILE
--dataset gendered
    reads  GENDERED_SCORES_DIR/gambit_plus_gendered_en-<tgt>_cometkiwi.parquet   (11 files)
    writes GENDERED_FILE

The score files are written by baseline_scores/score_gambit_plus_with_cometkiwi.py
and gendered_scores/score_gambit_plus_gendered_with_cometkiwi.py.

Run from the project root:
    python -m data_preparation.training.merge_scores --dataset baseline
    python -m data_preparation.training.merge_scores --dataset gendered
"""
import argparse
from pathlib import Path

import pandas as pd

from config import (
    BASELINE_FILE,
    BASELINE_SCORES_DIR,
    GENDERED_FILE,
    GENDERED_SCORES_DIR,
    SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
)
from utils.utils import validate_parquet


# For each dataset: where its score files are, how they are named,
# which source languages it has and where the merged file goes
DATASETS = {
    "baseline": {
        "input_dir": BASELINE_SCORES_DIR,
        "file_prefix": "gambit",
        "source_languages": SOURCE_LANGUAGES,
        "output_file": BASELINE_FILE,
    },
    "gendered": {
        "input_dir": GENDERED_SCORES_DIR,
        "file_prefix": "gambit_plus_gendered",
        # Only the English sources were rewritten as female / male
        "source_languages": ("en",),
        "output_file": GENDERED_FILE,
    },
}


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=list(DATASETS), required=True, help="Which scores to merge")
    parser.add_argument("--output_file", type=Path, default=None, help="Merged parquet file (default: BASELINE_FILE / GENDERED_FILE)")

    return parser.parse_args()


def get_input_files(input_dir, file_prefix, source_languages):
    files = [
        input_dir / f"{file_prefix}_{source}-{target}_cometkiwi.parquet"
        for source in source_languages
        for target in TARGET_LANGUAGES
    ]

    missing_files = [file for file in files if not file.is_file()]

    if missing_files:
        raise FileNotFoundError(
            "Missing score files:\n" +
            "\n".join(str(file) for file in missing_files)
        )

    return files


def main():
    args = get_args()

    dataset = DATASETS[args.dataset]
    output_file = args.output_file or dataset["output_file"]

    files = get_input_files(dataset["input_dir"], dataset["file_prefix"], dataset["source_languages"])

    merged_df = pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_parquet(output_file, index=False)

    if not validate_parquet(output_file):
        raise RuntimeError("Parquet validation failed.")

    print("\n" + "=" * 60)
    print(f"MERGE COMPLETED: {args.dataset}")
    print("=" * 60)

    print("Files merged:", len(files))
    print("Total rows:", f"{len(merged_df):,}")

    print("\nRows per language pair:")
    print(merged_df["lang_pair"].value_counts().sort_index().to_string())

    print("\nSaved to:", output_file.resolve())


if __name__ == "__main__":
    main()
