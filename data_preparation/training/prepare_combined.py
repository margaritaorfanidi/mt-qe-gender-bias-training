import argparse
from pathlib import Path

import pandas as pd

from config import BASELINE_FILE, GENDERED_FILE, SPLIT_FILE, SPLITS_DIR


def get_args():
    parser = argparse.ArgumentParser(description="Setup 3 (combined): English from gendered, other sources from baseline.")
    parser.add_argument("--baseline_file", type=str, default=str(BASELINE_FILE), help="Path to the baseline parquet file")
    parser.add_argument("--gendered_file", type=str, default=str(GENDERED_FILE), help="Path to the gendered parquet file")
    parser.add_argument("--split_file", type=str, default=str(SPLIT_FILE), help="Path to split_ids.csv (id, split)")
    parser.add_argument("--output_dir", type=str, default=str(SPLITS_DIR / "combined"), help="Folder for train.csv, validation.csv, test.csv")
    return parser.parse_args()


def baseline_to_long(df):
    # Same as setup 1: masc and fem both get score_mean.
    masc = pd.DataFrame({
        "id": df["id"],
        "lang_pair": df["lang_pair"],
        "source_variant": "baseline",
        "gender": "masc",
        "src": df["source"],
        "mt": df["masc"],
        "score": df["score_mean"],
        "original_score": df["masc_score"],
    })

    fem = pd.DataFrame({
        "id": df["id"],
        "lang_pair": df["lang_pair"],
        "source_variant": "baseline",
        "gender": "fem",
        "src": df["source"],
        "mt": df["fem"],
        "score": df["score_mean"],
        "original_score": df["fem_score"],
    })

    return pd.concat([masc, fem])


def gendered_to_long(df):
    # Same as setup 2: each translation keeps its own score.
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

    return pd.concat([masc, fem])


def main():
    args = get_args()

    # ============================================================
    # Load
    # ============================================================
    baseline = pd.read_parquet(args.baseline_file)
    gendered = pd.read_parquet(args.gendered_file)
    split = pd.read_csv(args.split_file)

    # ============================================================
    # From baseline, drop only the English rows that have a gendered version
    # ============================================================
    is_english = baseline["lang_pair"].str.startswith("en-")
    in_gendered = baseline["id"].isin(gendered["id"])
    replaced = is_english & in_gendered

    baseline_other = baseline[~replaced]

    print(f"Baseline rows: {len(baseline)}")
    print(f"  English with gendered version (dropped, replaced by gendered): {replaced.sum()}")
    print(f"  English without gendered version (kept): {(is_english & ~in_gendered).sum()}")
    print(f"  Other sources (kept): {(~is_english).sum()}")
    print(f"Gendered rows: {len(gendered)}")

    print(f"\nEnglish ids in baseline: {baseline.loc[is_english, 'id'].nunique()}")
    print(f"Ids in gendered: {gendered['id'].nunique()}")

    # ============================================================
    # Long format and combine
    # ============================================================
    combined = pd.concat([
        baseline_to_long(baseline_other),
        gendered_to_long(gendered),
    ])

    # ============================================================
    # Attach split by id
    # ============================================================
    combined = combined.merge(split, on="id", how="left", validate="many_to_one")

    missing = combined["split"].isna().sum()
    if missing > 0:
        raise ValueError(f"{missing} rows have an id that is not in the split file")

    combined = combined.sort_values(["id", "lang_pair", "source_variant", "gender"]).reset_index(drop=True)

    # ============================================================
    # Save each split
    # ============================================================
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name in ["train", "validation", "test"]:
        part = combined[combined["split"] == name].drop(columns="split")

        output_file = output_dir / f"{name}.csv"
        part.to_csv(output_file, index=False, encoding="utf-8")

        print(f"\n{name}: {len(part)} rows")
        print(part["source_variant"].value_counts().to_string())
        print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()