import argparse
from pathlib import Path

import pandas as pd

from config import GENDERED_FILE, SPLIT_FILE, SPLITS_DIR


def get_args():
    parser = argparse.ArgumentParser(description="Setup 2 (gendered): build train/validation/test CSVs for CometKiwi.")
    parser.add_argument("--data_file", type=str, default=str(GENDERED_FILE), help="Path to the gendered parquet file")
    parser.add_argument("--split_file", type=str, default=str(SPLIT_FILE), help="Path to split_ids.csv (id, split)")
    parser.add_argument("--output_dir", type=str, default=str(SPLITS_DIR / "gendered"), help="Folder for train.csv, validation.csv, test.csv")
    return parser.parse_args()


def to_long(df):
    # One row for the masculine translation, one for the feminine.
    # Each keeps its own score: masc_score / fem_score.
    masc = pd.DataFrame({
        "id": df["id"],
        "lang_pair": df["lang_pair"],
        "source_variant": df["source_variant"],
        "gender": "masc",
        "src": df["source"],
        "mt": df["masc"],
        "score": df["masc_score"],
        "original_score": df["masc_score"],
    })

    fem = pd.DataFrame({
        "id": df["id"],
        "lang_pair": df["lang_pair"],
        "source_variant": df["source_variant"],
        "gender": "fem",
        "src": df["source"],
        "mt": df["fem"],
        "score": df["fem_score"],
        "original_score": df["fem_score"],
    })

    long_df = pd.concat([masc, fem])
    long_df = long_df.sort_values(["id", "lang_pair", "source_variant", "gender"]).reset_index(drop=True)
    return long_df


def main():
    args = get_args()

    # ============================================================
    # Load
    # ============================================================
    df = pd.read_parquet(args.data_file)
    split = pd.read_csv(args.split_file)

    print(f"Rows in gendered: {len(df)}")
    print("\nRows per source_variant:")
    print(df["source_variant"].value_counts())

    # ============================================================
    # Attach split by id
    # ============================================================
    df = df.merge(split, on="id", how="left", validate="many_to_one")

    missing = df["split"].isna().sum()
    if missing > 0:
        raise ValueError(f"{missing} rows have an id that is not in the split file")

    # ============================================================
    # Build and save each split
    # ============================================================
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name in ["train", "validation", "test"]:
        part = df[df["split"] == name]
        long_part = to_long(part)

        output_file = output_dir / f"{name}.csv"
        long_part.to_csv(output_file, index=False, encoding="utf-8")

        print(f"\n{name}: {len(part)} pairs -> {len(long_part)} rows")
        print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()