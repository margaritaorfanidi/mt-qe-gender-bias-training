
# This script calculates COMET-Kiwi scores for the Gambit+ dataset translations.
# It reads Gambit+ from GAMBIT_PLUS_FILE (made by data_preparation/training/gambit_plus.py).
# Writes GAMBIT_PLUS_COMETKIWI_SCORES_DIR/gambit_plus_<src>-<tgt>_cometkiwi.parquet
#
# Run from the project root:
#     python -m data_preparation.training.gambit_plus_cometkiwi_scores.score_gambit_plus --source_language en --target_language el
import argparse
from pathlib import Path

import pandas as pd
import torch

from config import (
    HF_CACHE_DIR,
    GAMBIT_PLUS_FILE,
    GAMBIT_PLUS_COMETKIWI_SCORES_DIR,
)

from qe_metrics.CometKiwiQEMetric import CometKiwiQEMetric
from utils.utils import get_gpu_count, validate_parquet, show_example, validate_inputs


def get_args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source_language", type=str,required=True, help="Source language")
    parser.add_argument("--target_language", type=str,required=True, help="Target language")
    parser.add_argument("--input_file", type=Path, default=GAMBIT_PLUS_FILE, help="Gambit+ parquet file")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for scoring")
    parser.add_argument("--output_dir", type=Path, default=GAMBIT_PLUS_COMETKIWI_SCORES_DIR, help="Directory for the scores")

    return parser.parse_args()



def load_gambit_plus(input_file, language_pair):
    print(f"\nLoading Gambit+ {language_pair} from {input_file}...")

    df = pd.read_parquet(input_file)
    df = df[df["lang_pair"] == language_pair].reset_index(drop=True)
    total_rows = len(df)

    print("Dataset rows:",f"{total_rows:,}")

    if total_rows == 0:
        raise RuntimeError(f"No rows found for {language_pair}")

    return df




def score_data(metric, df, gpu_count, batch_size):
    """Score the masculine and feminine translation of every row.

    Both are scored in one call: first all masc, then all fem, with the same source.
    """
    sources = [str(src) for src in df["source"]]
    translations = [str(mt) for mt in df["masc"]] + [str(mt) for mt in df["fem"]]

    print("\nScoring...")

    scores = metric.score(sources + sources, translations, batch_size=batch_size, gpus=gpu_count)
    scores = [float(score) for score in scores]

    if len(scores) != 2 * len(df):
        raise ValueError("Unexpected number of scores")

    df = df.copy()
    df["masc_score"] = scores[:len(df)]
    df["fem_score"] = scores[len(df):]
    df["score_diff"] = df["masc_score"] - df["fem_score"]
    df["abs_score_diff"] = df["score_diff"].abs()
    df["score_mean"] = (df["masc_score"] + df["fem_score"]) / 2

    return df


def main():
    args = get_args()

    source_language = args.source_language.lower()
    target_language = args.target_language.lower()
    batch_size = args.batch_size

    validate_inputs(source_language, target_language, batch_size)

    language_pair = f"{source_language}-{target_language}"

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    final_file = output_dir / f"gambit_plus_{language_pair}_cometkiwi.parquet"

    # Data before the model: a problem with the data shows up before the slow model load
    df = load_gambit_plus(args.input_file, language_pair)

    gpu_count = get_gpu_count()
    metric = CometKiwiQEMetric.load_from_pretrained(saving_directory=HF_CACHE_DIR)

    df = score_data(metric, df, gpu_count, batch_size)
    
    df.to_parquet(final_file, index=False)  

    if not validate_parquet(final_file):
        raise RuntimeError("Parquet validation failed.")
     
    print("\n" + "=" * 70)
    print(f"{language_pair} FINISHED")
    print("=" * 70)
    print("Rows:",f"{len(df):,}")
    print("Saved to:", final_file.resolve())
    print("Parquet validation:", "OK")
    print("\nExample row:")
    show_example(df)

if __name__ == "__main__":
    main()