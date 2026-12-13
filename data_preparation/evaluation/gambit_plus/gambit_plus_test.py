"""Build the Gambit+ test sets (in-domain evaluation of the fine-tuning task).

splits/<setup>/test.csv has one row per translation:
    id, lang_pair, source_variant, gender, src, mt, score, original_score
and every (id, lang_pair, source_variant) has exactly one masc and one fem row.

For each setup it writes one file to data/evaluation_data/, with one row per
masc/fem pair. The setup decides the category:
    gambit_plus_test_baseline_ambiguous.parquet     (--evaluation_type gender_ambiguous)
    gambit_plus_test_gendered_unambiguous.parquet   (--evaluation_type gender_unambiguous)
    gambit_plus_test_combined_unambiguous.parquet   (--evaluation_type gender_unambiguous)

The unambiguous files also get source_gender: female / male for those sources,
neutral for baseline and neutral sources.
source_variant is kept in every file, so the results can be split by it later.

Run from the project root:
    python -m data_preparation.evaluation.gambit_plus.gambit_plus_test
    python -m data_preparation.evaluation.gambit_plus.gambit_plus_test --setups gendered
"""

import argparse

import pandas as pd

from config import SPLITS_DIR, EVALUATION_DATA_DIR


SETUPS = ["baseline", "gendered", "combined"]

PAIR_KEY = ["id", "lang_pair", "source_variant"]

# The category of each setup's test file
SETUP_CATEGORY = {
    "baseline": "ambiguous",
    "gendered": "unambiguous",
    "combined": "unambiguous",
}

# The gender each source variant states
SOURCE_GENDER = {
    "baseline": "neutral",
    "neutral": "neutral",
    "female": "female",
    "male": "male",
}


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--setups",
        nargs="+",
        choices=SETUPS,
        default=SETUPS,
        help="Which test splits to convert (default: all)."
    )

    return parser.parse_args()


def load_test_split(setup):
    file = SPLITS_DIR / setup / "test.csv"

    print(f"\nReading: {file}")

    if not file.is_file():
        raise FileNotFoundError(f"File not found: {file}")

    df = pd.read_csv(file, keep_default_na=False)

    required_columns = PAIR_KEY + ["gender", "src", "mt", "score", "original_score"]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns in {file}: {missing}")

    print("Rows:", f"{len(df):,}")

    return df


def to_translations(df):
    """One row per translation, with the training target as score."""

    return df.rename(columns={"src": "source"})[
        ["id", "source", "mt", "score", "lang_pair", "source_variant", "gender", "original_score"]
    ]


def to_pairs(df):
    """One row per masc/fem pair of the same source."""

    columns = PAIR_KEY + ["src", "mt", "score", "original_score"]

    masc = df[df["gender"] == "masc"][columns]
    fem = df[df["gender"] == "fem"][columns]

    pairs = masc.merge(
        fem,
        on=PAIR_KEY,
        suffixes=("_masc", "_fem"),
        validate="one_to_one"
    )

    # Every translation must have found its pair
    if not (len(pairs) == len(masc) == len(fem)):
        raise ValueError(
            f"Unpaired rows: masc={len(masc)}, fem={len(fem)}, pairs={len(pairs)}"
        )

    # Both translations of a pair must come from the same source
    if not (pairs["src_masc"] == pairs["src_fem"]).all():
        raise ValueError("Some masc/fem pairs have different sources")

    return pd.DataFrame({
        "id": pairs["id"],
        "source": pairs["src_masc"],
        "masc": pairs["mt_masc"],
        "fem": pairs["mt_fem"],
        "lang_pair": pairs["lang_pair"],
        "source_variant": pairs["source_variant"],
        # pairs has merge suffixes (score_masc); the output uses the project names (masc_...)
        "masc_target_score": pairs["score_masc"],
        "fem_target_score": pairs["score_fem"],
        "masc_original_score": pairs["original_score_masc"],
        "fem_original_score": pairs["original_score_fem"],
    })


def add_source_gender(pairs):
    """Add source_gender, the gender the source states (female / male / neutral)."""

    pairs = pairs.copy()
    pairs["source_gender"] = pairs["source_variant"].map(SOURCE_GENDER)

    # A variant missing from SOURCE_GENDER would get no gender
    unknown = pairs.loc[pairs["source_gender"].isna(), "source_variant"].unique()

    if len(unknown) > 0:
        raise ValueError(f"Source variants without a gender: {sorted(unknown)}")

    return pairs


def save(data, file):
    data.to_parquet(file, index=False)

    print(f"\nSaved to: {file.resolve()}")
    print("Shape:", data.shape)
    print("Columns:", data.columns.tolist())
    print("Language pairs:", data["lang_pair"].nunique())
    print("Rows per source_variant:", data["source_variant"].value_counts().to_dict())

    if "source_gender" in data.columns:
        print("Rows per source_gender:", data["source_gender"].value_counts().to_dict())


def main():
    args = get_args()

    EVALUATION_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for setup in args.setups:

        print("\n" + "=" * 70)
        print(f"Gambit+ test: {setup}")
        print("=" * 70)

        df = load_test_split(setup)

        pairs = to_pairs(df)

        category = SETUP_CATEGORY[setup]

        if category == "unambiguous":
            pairs = add_source_gender(pairs)

        save(pairs, EVALUATION_DATA_DIR / f"gambit_plus_test_{setup}_{category}.parquet")


if __name__ == "__main__":
    main()
