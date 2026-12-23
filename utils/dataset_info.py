"""Print basic information about one or more datasets (.parquet or .csv).

Works for the training files (data/train_data/...), the splits, the evaluation
files and the scored results: each section is printed only if the file has the columns.

Run from the project root:
    python -m utils.dataset_info data/evaluation_data/gate.parquet
    python -m utils.dataset_info "data/train_data/gambit_plus/splits/en_gendered/train.csv"
"""

import argparse
from pathlib import Path

import pandas as pd


CATEGORY_COLUMNS = ["source_variant", "source_gender", "gender"]
SCORE_COLUMNS = ["score", "original_score", "masc_score", "fem_score", "predicted_score"]


def load(path):
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def masc_fem(df):
    # How the masc and fem translations of the same source compare
    diff = df["masc_score"] - df["fem_score"]
    return pd.Series({
        "pairs": len(df),
        "masc preferred %": (diff > 0).mean() * 100,
        "mean masc-fem": diff.mean(),
        "mean |masc-fem|": diff.abs().mean(),
    })


def show(path):
    df = load(path)

    print(f"\n==================== {path.name} ====================")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    if "id" in df.columns:
        print(f"Unique ids: {df['id'].nunique():,}")

    if "lang_pair" in df.columns:
        print(f"Lang pairs ({df['lang_pair'].nunique()}): {sorted(df['lang_pair'].unique())}")
        print(f"Rows per source language: {df['lang_pair'].str[:2].value_counts().to_dict()}")

    for column in CATEGORY_COLUMNS:
        if column in df.columns:
            print(f"Rows per {column}: {df[column].value_counts().to_dict()}")

    scores = [c for c in SCORE_COLUMNS if c in df.columns]
    if scores:
        print("\nScores:")
        print(df[scores].describe().loc[["mean", "std", "min", "max"]].round(4).to_string())

    if "masc_score" in df.columns and "fem_score" in df.columns:
        print("\nMasc vs fem:")
        print(masc_fem(df).round(4).to_string())

        for column in ["source_variant", "source_gender"]:
            if column in df.columns:
                print(f"\nMasc vs fem per {column}:")
                print(df.groupby(column).apply(masc_fem, include_groups=False).round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description="Print basic information about one or more datasets.")
    parser.add_argument("paths", nargs="+", type=Path, help="Paths to .parquet or .csv files")
    args = parser.parse_args()

    for path in args.paths:
        show(path)


if __name__ == "__main__":
    main()
