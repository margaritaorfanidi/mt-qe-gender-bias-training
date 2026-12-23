"""
Dataset en_gendered: the English sources of Gambit+ without a gendered version
+ the gendered sources (neutral / female / male), in the format of the training.

Target score (score), per source_variant:
    baseline           (the original Gambit+ source) masc and fem get score_mean
    neutral            masc and fem get score_mean
    female             fem gets the higher of the two scores, masc the lower
                       (flipped when CometKiwi gave masc the higher score)
    male               masc gets the higher of the two scores, fem the lower
                       (flipped when CometKiwi gave fem the higher score)
original_score keeps the CometKiwi score of each translation.

The occupation (ISCO_ID, ISCO_NAME) comes from GAMBIT, as in en_ambiguous.

One row per translation:
    id | lang_pair | source_variant | gender | src | mt | score | original_score | ISCO_ID | ISCO_NAME

No train / validation / test split here (see make_split.py).

Run from the project root:
    python -m data_preparation.training.datasets.build_en_gendered
"""
import argparse
from pathlib import Path

import pandas as pd

from config import GAMBIT_PLUS_COMETKIWI_FILE, GAMBIT_PLUS_GENDERED_COMETKIWI_FILE, EN_GENDERED_FILE
from data_preparation.training.datasets.build_en_ambiguous import SORT_COLUMNS, add_occupation, load_english, to_long
from data_preparation.training.gendered_sources.filter_en_they_sources import load_gambit


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gambit_plus_file", type=Path, default=GAMBIT_PLUS_COMETKIWI_FILE, help="Gambit+ parquet file with scores (all sources)")
    parser.add_argument("--gendered_file", type=Path, default=GAMBIT_PLUS_GENDERED_COMETKIWI_FILE, help="Gambit+ gendered parquet file with scores")
    parser.add_argument("--output_file", type=Path, default=EN_GENDERED_FILE, help="Where to save the CSV")

    return parser.parse_args()


def gendered_targets(df):
    higher = df[["masc_score", "fem_score"]].max(axis=1)
    lower = df[["masc_score", "fem_score"]].min(axis=1)

    masc_target = df["score_mean"].copy()
    fem_target = df["score_mean"].copy()

    # female source: the fem translation must have the higher score
    female = df["source_variant"] == "female"
    masc_target[female] = lower[female]
    fem_target[female] = higher[female]

    # male source: the masc translation must have the higher score
    male = df["source_variant"] == "male"
    masc_target[male] = higher[male]
    fem_target[male] = lower[male]

    # neutral source: both keep score_mean
    return masc_target, fem_target


def main():
    args = get_args()

    original = load_english(args.gambit_plus_file)

    # ISCO_NAME comes from GAMBIT for all rows, as in en_ambiguous
    gendered = pd.read_parquet(args.gendered_file).drop(columns="ISCO_NAME")

    # From the original sources, drop the ones that have a gendered version:
    # their neutral variant is the same source
    in_gendered = original["id"].isin(gendered["id"])
    original = original[~in_gendered].reset_index(drop=True)

    gambit = load_gambit()
    original = add_occupation(original, gambit)
    gendered = add_occupation(gendered, gambit)

    print(f"English original rows without a gendered version: {len(original):,} ({original['id'].nunique():,} ids)")
    print(f"English original rows dropped (in gendered): {in_gendered.sum():,}")
    print(f"Gendered rows: {len(gendered):,} ({gendered['id'].nunique():,} ids)")

    flipped_female = (gendered["source_variant"] == "female") & (gendered["masc_score"] > gendered["fem_score"])
    flipped_male = (gendered["source_variant"] == "male") & (gendered["fem_score"] > gendered["masc_score"])

    print(f"\nFlipped female rows: {flipped_female.sum():,} of {(gendered['source_variant'] == 'female').sum():,}")
    print(f"Flipped male rows: {flipped_male.sum():,} of {(gendered['source_variant'] == 'male').sum():,}")

    masc_target, fem_target = gendered_targets(gendered)

    data = pd.concat([
        to_long(original, original["score_mean"], original["score_mean"]),
        to_long(gendered, masc_target, fem_target),
    ])
    data = data.sort_values(SORT_COLUMNS).reset_index(drop=True)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_file, index=False, encoding="utf-8")

    print("\nFinal dataset")
    print("Rows:", f"{len(data):,}")
    print("Rows per source_variant:", data["source_variant"].value_counts().to_dict())
    print("Columns:", data.columns.tolist())
    print(f"\nSaved to: {args.output_file}")


if __name__ == "__main__":
    main()
