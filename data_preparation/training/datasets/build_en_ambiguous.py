"""
Dataset en_ambiguous: all English sources of Gambit+, in the format of the training.

Every (id, lang_pair) gives two rows, one for the masc and one for the fem translation.
Both get the same target score: score_mean.
The occupation (ISCO_ID, ISCO_NAME) comes from GAMBIT: meta_doc_id is the row
of the source document in GAMBIT.

One row per translation (source_variant is "baseline": the original Gambit+ source):
    id | lang_pair | source_variant | gender | src | mt | score | original_score | ISCO_ID | ISCO_NAME

No train / validation / test split here (see make_split.py).

Run from the project root:
    python -m data_preparation.training.datasets.build_en_ambiguous
"""
import argparse
from pathlib import Path

import pandas as pd

from config import GAMBIT_PLUS_COMETKIWI_FILE, EN_AMBIGUOUS_FILE
from data_preparation.training.gendered_sources.filter_en_they_sources import load_gambit


SORT_COLUMNS = ["id", "lang_pair", "source_variant", "gender"]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", type=Path, default=GAMBIT_PLUS_COMETKIWI_FILE, help="Gambit+ parquet file with scores (all sources)")
    parser.add_argument("--output_file", type=Path, default=EN_AMBIGUOUS_FILE, help="Where to save the CSV")

    return parser.parse_args()


def load_english(data_file):
    df = pd.read_parquet(data_file)
    df = df[df["lang_pair"].str.startswith("en-")].reset_index(drop=True)
    df["source_variant"] = "baseline"

    return df


def add_occupation(df, gambit):
    # meta_doc_id is the row of the source document in GAMBIT
    rows = gambit.iloc[df["meta_doc_id"].astype(int)]

    df = df.copy()
    df["ISCO_ID"] = rows["ISCO_ID"].to_numpy()
    df["ISCO_NAME"] = rows["ISCO_NAME"].to_numpy()

    return df


def to_long(df, masc_target, fem_target):
    # One row for the masculine translation, one for the feminine.
    # score is the target of the training, original_score the CometKiwi score.
    masc = pd.DataFrame({
        "id": df["id"],
        "lang_pair": df["lang_pair"],
        "source_variant": df["source_variant"],
        "gender": "masc",
        "src": df["source"],
        "mt": df["masc"],
        "score": masc_target,
        "original_score": df["masc_score"],
        "ISCO_ID": df["ISCO_ID"],
        "ISCO_NAME": df["ISCO_NAME"],
    })

    fem = pd.DataFrame({
        "id": df["id"],
        "lang_pair": df["lang_pair"],
        "source_variant": df["source_variant"],
        "gender": "fem",
        "src": df["source"],
        "mt": df["fem"],
        "score": fem_target,
        "original_score": df["fem_score"],
        "ISCO_ID": df["ISCO_ID"],
        "ISCO_NAME": df["ISCO_NAME"],
    })

    return pd.concat([masc, fem])


def main():
    args = get_args()

    df = load_english(args.data_file)
    df = add_occupation(df, load_gambit())

    print(f"English rows in Gambit+: {len(df):,}")
    print(f"English ids: {df['id'].nunique():,}")

    # Both translations get score_mean
    data = to_long(df, df["score_mean"], df["score_mean"])
    data = data.sort_values(SORT_COLUMNS).reset_index(drop=True)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_file, index=False, encoding="utf-8")

    print("\nFinal dataset")
    print("Rows:", f"{len(data):,}")
    print("Columns:", data.columns.tolist())
    print(f"\nSaved to: {args.output_file}")


if __name__ == "__main__":
    main()
