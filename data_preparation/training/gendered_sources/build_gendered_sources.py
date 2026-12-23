"""
Build the Gambit+ gendered sources from the LLM output, without scores.

The LLM rewrote each they-source (made by filter_en_they_sources.py) as a female
and a male source. Its output, in REWRITTEN_DIR, has one row per source:
    id | source | ISCO_NAME | source_female | source_male | changed
Only the rows with changed=true are kept: the others the LLM could not rewrite.

Every kept source gets three variants (neutral = the original they-source,
female, male), each with the masc / fem translations of all en-* language pairs
from Gambit+. One row per source variant and language pair:
    id | lang_pair | source_variant | source | masc | fem | ISCO_NAME | meta_domain | meta_doc_id

Run from the project root:
    python -m data_preparation.training.gendered_sources.build_gendered_sources
"""
import argparse
from pathlib import Path

import pandas as pd

from config import GAMBIT_PLUS_FILE, GAMBIT_PLUS_GENDERED_FILE, REWRITTEN_DIR


# Which column of the LLM output each source variant comes from
VARIANT_COLUMNS = {
    "neutral": "source",
    "female": "source_female",
    "male": "source_male",
}

COLUMNS = ["id", "lang_pair", "source_variant", "source", "masc", "fem", "ISCO_NAME", "meta_domain", "meta_doc_id"]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rewritten_dir", type=Path, default=REWRITTEN_DIR, help="Directory with the LLM output (*_rewritten.csv)")
    parser.add_argument("--gambit_plus_file", type=Path, default=GAMBIT_PLUS_FILE, help="Gambit+ parquet file")
    parser.add_argument("--output_file", type=Path, default=GAMBIT_PLUS_GENDERED_FILE, help="Where to save the parquet file")

    return parser.parse_args()


def load_rewritten(rewritten_dir):
    files = sorted(rewritten_dir.glob("*_rewritten.csv"))

    if not files:
        raise FileNotFoundError(f"No *_rewritten.csv files in {rewritten_dir}")

    df = pd.concat(
        [pd.read_csv(file, dtype=str, keep_default_na=False) for file in files],
        ignore_index=True,
    )

    print(f"LLM files: {len(files)}")
    print(f"Rewritten sources: {len(df):,}")

    df = df[df["changed"].str.strip().str.lower() == "true"].reset_index(drop=True)

    print(f"With changed=true: {len(df):,}")

    if df["id"].duplicated().any():
        raise ValueError("Some ids appear more than once in the LLM output")

    # Same type as the id of Gambit+
    df["id"] = df["id"].astype("int64")

    return df


def to_variants(rewritten):
    """Three rows per source: neutral, female, male."""

    variants = []

    for variant, column in VARIANT_COLUMNS.items():
        variants.append(pd.DataFrame({
            "id": rewritten["id"],
            "source_variant": variant,
            "source": rewritten[column],
            "ISCO_NAME": rewritten["ISCO_NAME"],
            # Keeps the order of the LLM output in the final file
            "order": range(len(rewritten)),
        }))

    return pd.concat(variants, ignore_index=True)


def load_translations(gambit_plus_file, ids):
    """masc / fem and meta columns of all en-* language pairs, for the given ids."""

    df = pd.read_parquet(gambit_plus_file)
    df = df[df["lang_pair"].str.startswith("en-") & df["id"].isin(ids)]

    missing = set(ids) - set(df["id"])

    if missing:
        raise ValueError(f"{len(missing)} ids not found in Gambit+, e.g. {sorted(missing)[:10]}")

    return df[["id", "lang_pair", "masc", "fem", "meta_domain", "meta_doc_id"]]


def main():
    args = get_args()

    rewritten = load_rewritten(args.rewritten_dir)

    variants = to_variants(rewritten)
    translations = load_translations(args.gambit_plus_file, rewritten["id"])

    # Each source variant gets the translations of every en-* language pair
    data = variants.merge(translations, on="id", validate="many_to_many")

    # Sorted by language pair, then source (LLM order), then neutral / female / male
    data["variant_order"] = data["source_variant"].map(list(VARIANT_COLUMNS).index)
    data = data.sort_values(["lang_pair", "order", "variant_order"]).reset_index(drop=True)
    data = data[COLUMNS]

    # Every source must have its three variants in every language pair
    rows_per_pair = data.groupby(["id", "lang_pair"]).size()

    if not (rows_per_pair == len(VARIANT_COLUMNS)).all():
        raise ValueError("Some (id, lang_pair) do not have exactly one row per source variant")

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(args.output_file, index=False)

    print("\nFinal dataset")
    print("Shape:", data.shape)
    print("Columns:", data.columns.tolist())
    print("Sources:", f"{data['id'].nunique():,}")
    print("Language pairs:", sorted(data["lang_pair"].unique()))
    print("Rows per source_variant:", data["source_variant"].value_counts().to_dict())
    print(f"\nSaved to: {args.output_file}")


if __name__ == "__main__":
    main()
