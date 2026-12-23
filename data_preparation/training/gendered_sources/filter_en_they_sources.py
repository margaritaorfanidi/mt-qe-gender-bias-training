"""
Select the English Gambit+ sources that contain they/them/their, for the LLM rewriting.

Every English source appears once per target language with the same text,
so the sources are taken from one language pair (en-el); the rewritten sources
are later used for all en-* pairs.

The occupation (ISCO_ID, ISCO_NAME) comes from GAMBIT, the dataset Gambit+ was
built from: meta_doc_id is the row of the source document in GAMBIT.

Writes to THEY_SOURCES_DIR:
    they_sources.parquet          all selected sources
    chunks/they_sources_001.csv   100 rows each, the input of the LLM
    chunks/they_sources_002.csv
    ...

Run from the project root:
    python -m data_preparation.training.gendered_sources.filter_en_they_sources
"""
import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from config import GAMBIT_PLUS_FILE, HF_CACHE_DIR, HF_TOKEN, THEY_SOURCES_DIR


LANGUAGE_PAIR = "en-el"

THEY_PATTERN = r"\b(?:they|them|their|theirs|themselves|themself)\b"

CHUNK_SIZE = 100

# Columns of the chunks given to the LLM
CHUNK_COLUMNS = ["id", "source", "ISCO_NAME", "masc", "fem"]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=Path, default=GAMBIT_PLUS_FILE, help="Gambit+ parquet file")
    parser.add_argument("--output_dir", type=Path, default=THEY_SOURCES_DIR, help="Directory for the they-sources")

    return parser.parse_args()


def load_they_sources(input_file):
    df = pd.read_parquet(input_file)
    df = df[df["lang_pair"] == LANGUAGE_PAIR]
    df = df.drop_duplicates("source")[["id", "source", "meta_doc_id", "masc", "fem"]].reset_index(drop=True)

    print(f"Unique {LANGUAGE_PAIR} sources: {len(df):,}")

    has_they = df["source"].str.contains(THEY_PATTERN, case=False, regex=True)
    df = df[has_they].reset_index(drop=True)

    print(f"With they/them/their: {len(df):,}")

    return df


def load_gambit():
    # Downloads only the first time; later it finds the file in HF_CACHE_DIR
    file_path = hf_hub_download(
        repo_id="ailsntua/GAMBIT",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
        token=HF_TOKEN,
        cache_dir=HF_CACHE_DIR,
    )

    return pd.read_parquet(file_path)


def add_occupation(df, gambit):
    # meta_doc_id is the row of the source document in GAMBIT
    rows = gambit.iloc[df["meta_doc_id"].astype(int)].reset_index(drop=True)

    df = df.copy()
    df["ISCO_ID"] = rows["ISCO_ID"]
    df["ISCO_NAME"] = rows["ISCO_NAME"]

    return df


def save_chunks(df, chunks_dir):
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Old chunks are removed, so none is left over from a run with more chunks
    for old_file in chunks_dir.glob("they_sources_*.csv"):
        old_file.unlink()

    chunk_count = 0

    for start in range(0, len(df), CHUNK_SIZE):
        chunk_count += 1
        chunk = df.iloc[start:start + CHUNK_SIZE][CHUNK_COLUMNS]

        # utf-8-sig, so that Excel shows the Greek text correctly
        chunk.to_csv(chunks_dir / f"they_sources_{chunk_count:03d}.csv", index=False, encoding="utf-8-sig")

    return chunk_count


def main():
    args = get_args()

    df = load_they_sources(args.input_file)
    df = add_occupation(df, load_gambit())

    args.output_dir.mkdir(parents=True, exist_ok=True)

    output_file = args.output_dir / "they_sources.parquet"
    df.to_parquet(output_file, index=False)

    chunks_dir = args.output_dir / "chunks"
    chunk_count = save_chunks(df, chunks_dir)

    print("\nColumns:", df.columns.tolist())
    print(f"Saved to: {output_file}")
    print(f"Chunks: {chunk_count} files of up to {CHUNK_SIZE} rows in {chunks_dir}")


if __name__ == "__main__":
    main()
