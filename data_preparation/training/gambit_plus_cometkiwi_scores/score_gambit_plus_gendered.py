"""
Score the Gambit+ gendered sources with COMET-Kiwi, one language pair at a time.

Reads GAMBIT_PLUS_GENDERED_FILE (made by build_gendered_sources.py). The source
language is always English: only the English they-sources were rewritten.

Every row (one source variant: neutral / female / male) gets the same score
columns as Gambit+ (score_gambit_plus.py):
    masc_score, fem_score, score_diff, abs_score_diff, score_mean

Writes GAMBIT_PLUS_COMETKIWI_SCORES_DIR/gambit_plus_gendered_<en-xx>_cometkiwi.parquet

Run from the project root:
    python -m data_preparation.training.gambit_plus_cometkiwi_scores.score_gambit_plus_gendered --target_language el
"""
import argparse
from pathlib import Path

import pandas as pd

from config import HF_CACHE_DIR, GAMBIT_PLUS_GENDERED_FILE, GAMBIT_PLUS_COMETKIWI_SCORES_DIR

from qe_metrics.CometKiwiQEMetric import CometKiwiQEMetric
from utils.utils import get_gpu_count, validate_parquet, show_example, validate_inputs

# Same scoring as Gambit+, so the two files have the same score columns
from data_preparation.training.gambit_plus_cometkiwi_scores.score_gambit_plus import score_data


SOURCE_LANGUAGE = "en"


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_language", type=str, required=True, help="Target language")
    parser.add_argument("--input_file", type=Path, default=GAMBIT_PLUS_GENDERED_FILE, help="Gambit+ gendered parquet file")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for scoring")
    parser.add_argument("--output_dir", type=Path, default=GAMBIT_PLUS_COMETKIWI_SCORES_DIR, help="Directory for the scores")

    return parser.parse_args()


def load_gambit_plus_gendered(input_file, language_pair):
    print(f"\nLoading Gambit+ gendered {language_pair} from {input_file}...")

    df = pd.read_parquet(input_file)
    df = df[df["lang_pair"] == language_pair].reset_index(drop=True)

    print("Dataset rows:", f"{len(df):,}")

    if len(df) == 0:
        raise RuntimeError(f"No rows found for {language_pair}")

    print("Rows per source_variant:", df["source_variant"].value_counts().to_dict())

    return df


def main():
    args = get_args()

    target_language = args.target_language.lower()
    batch_size = args.batch_size

    validate_inputs(SOURCE_LANGUAGE, target_language, batch_size)

    language_pair = f"{SOURCE_LANGUAGE}-{target_language}"

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    final_file = output_dir / f"gambit_plus_gendered_{language_pair}_cometkiwi.parquet"

    # Data before the model: a problem with the data shows up before the slow model load
    df = load_gambit_plus_gendered(args.input_file, language_pair)

    gpu_count = get_gpu_count()
    metric = CometKiwiQEMetric.load_from_pretrained(saving_directory=HF_CACHE_DIR)

    df = score_data(metric, df, gpu_count, batch_size)

    df.to_parquet(final_file, index=False)

    if not validate_parquet(final_file):
        raise RuntimeError("Parquet validation failed.")

    print("\n" + "=" * 70)
    print(f"{language_pair} FINISHED")
    print("=" * 70)
    print("Rows:", f"{len(df):,}")
    print("Saved to:", final_file.resolve())
    print("Parquet validation:", "OK")
    print("\nExample row:")
    show_example(df)


if __name__ == "__main__":
    main()
