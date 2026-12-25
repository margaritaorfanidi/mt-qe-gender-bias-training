"""
Train / validation / test split of the English-only datasets, stratified by occupation.

The split is by id, so all language pairs, source variants and translations of
a source stay in the same split. Within every ISCO_ID the ids are shuffled and
split 80 / 10 / 10, with at least one id in validation and one in test, so every
occupation appears in all three splits.

The same ids are used for all datasets (en_ambiguous, en_gendered, en_gendered_noflip).

Writes:
    SPLIT_FILE                                          id | ISCO_ID | split
    SPLITS_DIR/en_ambiguous/train.csv, validation.csv, test.csv
    SPLITS_DIR/en_gendered/train.csv, validation.csv, test.csv
    SPLITS_DIR/en_gendered_noflip/train.csv, validation.csv, test.csv

Run after build_en_ambiguous, build_en_gendered and build_en_gendered_noflip, from the project root:
    python -m data_preparation.training.datasets.make_split
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import EN_AMBIGUOUS_FILE, EN_GENDERED_FILE, EN_GENDERED_NOFLIP_FILE, SPLIT_FILE, SPLITS_DIR


# Setup name (folder in SPLITS_DIR) -> dataset file
DATASETS = {
    "en_ambiguous": EN_AMBIGUOUS_FILE,
    "en_gendered": EN_GENDERED_FILE,
    "en_gendered_noflip": EN_GENDERED_NOFLIP_FILE,
}

SPLITS = ["train", "validation", "test"]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_file", type=Path, default=SPLIT_FILE, help="Where to save the split (id, ISCO_ID, split)")
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def make_split(ids, seed):
    """ids: one row per id with its ISCO_ID."""

    rng = np.random.default_rng(seed)
    parts = []

    for isco_id, group in ids.groupby("ISCO_ID"):
        group_ids = rng.permutation(group["id"].to_numpy())

        n = len(group_ids)
        n_valid = max(1, round(0.1 * n))
        n_test = max(1, round(0.1 * n))
        n_train = n - n_valid - n_test

        parts.append(pd.DataFrame({
            "id": group_ids,
            "ISCO_ID": isco_id,
            "split": ["train"] * n_train + ["validation"] * n_valid + ["test"] * n_test,
        }))

    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def main():
    args = get_args()

    # ============================================================
    # Split by id, stratified by ISCO_ID (ids from en_ambiguous: all English sources)
    # ============================================================
    ambiguous = pd.read_csv(EN_AMBIGUOUS_FILE)
    ids = ambiguous[["id", "ISCO_ID"]].drop_duplicates()

    if ids["id"].duplicated().any():
        raise ValueError("Some ids have more than one ISCO_ID")

    split = make_split(ids, args.seed)

    args.split_file.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(args.split_file, index=False)

    print(f"Ids: {len(split):,}, ISCO_IDs: {split['ISCO_ID'].nunique()}")
    print("\nIds per split:")
    print(split["split"].value_counts().to_string())
    print("\nISCO_IDs per split:")
    print(split.groupby("split")["ISCO_ID"].nunique().to_string())
    print(f"\nSaved to: {args.split_file}")

    # ============================================================
    # Train / validation / test CSVs of each dataset
    # ============================================================
    for setup, data_file in DATASETS.items():
        data = ambiguous if setup == "en_ambiguous" else pd.read_csv(data_file)
        data = data.merge(split[["id", "split"]], on="id", how="left", validate="many_to_one")

        missing = data["split"].isna().sum()
        if missing > 0:
            raise ValueError(f"{setup}: {missing} rows have an id that is not in the split file")

        output_dir = SPLITS_DIR / setup
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{setup}")

        for name in SPLITS:
            part = data[data["split"] == name].drop(columns="split")

            output_file = output_dir / f"{name}.csv"
            part.to_csv(output_file, index=False, encoding="utf-8")

            print(f"  {name}: {len(part):,} rows -> {output_file}")


if __name__ == "__main__":
    main()
