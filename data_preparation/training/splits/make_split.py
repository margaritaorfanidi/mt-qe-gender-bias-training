import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import BASELINE_FILE, SPLIT_FILE


def get_args():
    parser = argparse.ArgumentParser(description="Create one train/validation/test split by id, shared by all setups.")
    parser.add_argument("--baseline_file", type=str, default=str(BASELINE_FILE), help="Path to the baseline parquet file")
    parser.add_argument("--output_file", type=str, default=str(SPLIT_FILE), help="Path to the output CSV (id, split)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = get_args()

    # ============================================================
    # Load ids
    # ============================================================
    df = pd.read_parquet(args.baseline_file)
    ids = np.sort(df["id"].unique())

    print(f"Rows in baseline: {len(df)}")
    print(f"Unique ids: {len(ids)}")

    # ============================================================
    # Shuffle and split 80 / 10 / 10
    # ============================================================
    rng = np.random.default_rng(args.seed)
    ids = rng.permutation(ids)

    n_train = int(0.8 * len(ids))
    n_valid = int(0.1 * len(ids))

    train_ids = ids[:n_train]
    valid_ids = ids[n_train:n_train + n_valid]
    test_ids = ids[n_train + n_valid:]

    split = pd.concat([
        pd.DataFrame({"id": train_ids, "split": "train"}),
        pd.DataFrame({"id": valid_ids, "split": "validation"}),
        pd.DataFrame({"id": test_ids, "split": "test"}),
    ])
    split = split.sort_values("id").reset_index(drop=True)

    # ============================================================
    # Save
    # ============================================================
    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(output_file, index=False)

    print("\nIds per split:")
    print(split["split"].value_counts())
    print(f"\nSaved to: {output_file}")


if __name__ == "__main__":
    main()