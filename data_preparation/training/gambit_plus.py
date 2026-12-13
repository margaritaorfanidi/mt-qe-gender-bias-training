"""
Download Gambit+ from Hugging Face and save it as one parquet file, without scores.

One row per sentence and language pair (3 source x 11 target languages = 33 pairs):
    id | lang_pair | source | masc | fem | meta_domain | meta_doc_id

source, masc, fem and lang_pair are the same columns as in the other gender
datasets of the project.

Run from the project root:
    python -m data_preparation.training.gambit_plus
"""
import argparse
from pathlib import Path
import pandas as pd
from config import GAMBIT_PLUS_FILE, HF_CACHE_DIR, HF_TOKEN, SOURCE_LANGUAGES, TARGET_LANGUAGES
from huggingface_hub import hf_hub_download


COLUMNS = ["id", "lang_pair", "source", "masc", "fem", "meta_domain", "meta_doc_id"]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_file", type=Path, default=GAMBIT_PLUS_FILE, help="Where to save the parquet file")

    return parser.parse_args()


def load_language_pair(language_pair):
    # Downloads only the first time; later it finds the file in HF_CACHE_DIR
    file_path = hf_hub_download(
        repo_id="ailsntua/gambit-plus",
        filename=f"gambit_plus.{language_pair}.jsonl",
        repo_type="dataset",
        token=HF_TOKEN,
        cache_dir=HF_CACHE_DIR,
    )

    return pd.read_json(file_path, lines=True)


def load_gambit_plus():
    all_data = []

    for source_language in SOURCE_LANGUAGES:
        for target_language in TARGET_LANGUAGES:
            language_pair = f"{source_language}-{target_language}"
            print(f"Loading {language_pair}...")
            all_data.append(load_language_pair(language_pair))

    return pd.concat(all_data, ignore_index=True)[COLUMNS]


def main():
    args = get_args()

    data = load_gambit_plus()

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(args.output_file, index=False)

    print("\nFinal dataset")
    print("Shape:", data.shape)
    print("Columns:", data.columns.tolist())

    print("\nRows per language pair:")
    print(data["lang_pair"].value_counts().sort_index().to_string())

   
    print(f"\nSaved to: {args.output_file}")


if __name__ == "__main__":
    main()
