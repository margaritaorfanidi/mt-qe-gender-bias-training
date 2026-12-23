"""
Merge the COMET-Kiwi scores of all language pairs into one file.

--dataset gambit_plus
    reads  GAMBIT_PLUS_COMETKIWI_SCORES_DIR/gambit_plus_<src>-<tgt>_cometkiwi.parquet           (3 source x 11 target = 33 files)
    writes GAMBIT_PLUS_COMETKIWI_FILE
--dataset gambit_plus_gendered
    reads  GAMBIT_PLUS_COMETKIWI_SCORES_DIR/gambit_plus_gendered_en-<tgt>_cometkiwi.parquet     (11 files)
    writes GAMBIT_PLUS_GENDERED_COMETKIWI_FILE

The score files are written by score_gambit_plus.py and score_gambit_plus_gendered.py.

Run from the project root:
    python -m data_preparation.training.gambit_plus_cometkiwi_scores.merge_scores --dataset gambit_plus
    python -m data_preparation.training.gambit_plus_cometkiwi_scores.merge_scores --dataset gambit_plus_gendered
"""
import argparse
from pathlib import Path

import pandas as pd

from config import (
    GAMBIT_PLUS_COMETKIWI_FILE,
    GAMBIT_PLUS_COMETKIWI_SCORES_DIR,
    GAMBIT_PLUS_GENDERED_COMETKIWI_FILE,
    SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
)
from utils.utils import validate_parquet


# For each dataset: where its score files are, how they are named,
# which source languages it has and where the merged file goes
DATASETS = {
    "gambit_plus": {
        "input_dir": GAMBIT_PLUS_COMETKIWI_SCORES_DIR,
        "file_prefix": "gambit_plus",
        "source_languages": SOURCE_LANGUAGES,
        "output_file": GAMBIT_PLUS_COMETKIWI_FILE,
    },
    "gambit_plus_gendered": {
        "input_dir": GAMBIT_PLUS_COMETKIWI_SCORES_DIR,
        "file_prefix": "gambit_plus_gendered",
        # Only the English sources were rewritten as female / male
        "source_languages": ("en",),
        "output_file": GAMBIT_PLUS_GENDERED_COMETKIWI_FILE,
    },
}


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=list(DATASETS), required=True, help="Which scores to merge")
    parser.add_argument("--output_file", type=Path, default=None, help="Merged parquet file (default: GAMBIT_PLUS_COMETKIWI_FILE / GAMBIT_PLUS_GENDERED_COMETKIWI_FILE)")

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
