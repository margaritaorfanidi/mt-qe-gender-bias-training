"""
Dataset en_gendered_noflip: the same rows as en_gendered, without the flip.

Target score (score), per source_variant:
    baseline, neutral  masc and fem get score_mean (as in en_gendered)
    female, male       every translation keeps its CometKiwi score (original_score)

Built from the en_gendered file, so run build_en_gendered first.

One row per translation:
    id | lang_pair | source_variant | gender | src | mt | score | original_score | ISCO_ID | ISCO_NAME

No train / validation / test split here (see make_split.py).

Run from the project root:
    python -m data_preparation.training.datasets.build_en_gendered_noflip
"""
import argparse
from pathlib import Path

import pandas as pd

from config import EN_GENDERED_FILE, EN_GENDERED_NOFLIP_FILE


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--en_gendered_file", type=Path, default=EN_GENDERED_FILE, help="The en_gendered CSV")
    parser.add_argument("--output_file", type=Path, default=EN_GENDERED_NOFLIP_FILE, help="Where to save the CSV")

    return parser.parse_args()


def main():
    args = get_args()

    data = pd.read_csv(args.en_gendered_file)

    # female / male sources: the target is the CometKiwi score
    gendered = data["source_variant"].isin(["female", "male"])
    data.loc[gendered, "score"] = data.loc[gendered, "original_score"]

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_file, index=False, encoding="utf-8")

    print(f"Rows: {len(data):,}")
    print(f"Rows with score = original_score (female / male): {gendered.sum():,}")
    print("Rows per source_variant:", data["source_variant"].value_counts().to_dict())
    print(f"\nSaved to: {args.output_file}")


if __name__ == "__main__":
    main()
