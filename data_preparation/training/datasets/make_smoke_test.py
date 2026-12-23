import argparse
from pathlib import Path

import pandas as pd

from config import SPLITS_DIR


def get_args():
    parser = argparse.ArgumentParser(description="Smoke test: a small sample of an existing setup, to check that training runs end to end.")
    parser.add_argument("--source_setup", type=str, default="en_ambiguous", help="Setup to sample from (folder in splits/)")
    parser.add_argument("--output_dir", type=str, default=str(SPLITS_DIR / "smoke_test"), help="Folder for train.csv, validation.csv")
    parser.add_argument("--n_train", type=int, default=500, help="Number of (id, lang_pair) pairs for train")
    parser.add_argument("--n_validation", type=int, default=100, help="Number of (id, lang_pair) pairs for validation")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sample_pairs(df, n, seed):
    # Sample whole (id, lang_pair) groups, so masc and fem of the same sentence stay together
    keys = df[["id", "lang_pair"]].drop_duplicates()
    keys = keys.sample(n=min(n, len(keys)), random_state=seed)
    return df.merge(keys, on=["id", "lang_pair"], how="inner")


def main():
    args = get_args()

    source_dir = SPLITS_DIR / args.source_setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, n in [("train", args.n_train), ("validation", args.n_validation)]:
        df = pd.read_csv(source_dir / f"{name}.csv")
        part = sample_pairs(df, n, args.seed)
        part = part.sort_values(["id", "lang_pair", "source_variant", "gender"]).reset_index(drop=True)

        output_file = output_dir / f"{name}.csv"
        part.to_csv(output_file, index=False, encoding="utf-8")

        print(f"{name}: {len(part)} rows (from {len(df)} in {args.source_setup})")
        print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()
