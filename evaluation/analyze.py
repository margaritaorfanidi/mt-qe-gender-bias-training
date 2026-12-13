"""Compute the main metrics of one experiment (the CPU step after score_dataset.py).

An experiment is one scored file, <name>_scored.parquet, written by score_dataset.py
together with <name>.json (dataset, model, evaluation type).
It prints the main metrics and saves them as one row next to the scored file:
    <name>_statistics.csv

Run from the project root:
    python -m evaluation.analyze --scored_file results/GATE_cometkiwi_gender_ambiguous_scored.parquet
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation.analysis.GenderAmbiguousAnalysis import GenderAmbiguousAnalysis
from evaluation.analysis.GenderUnambiguousAnalysis import GenderUnambiguousAnalysis
from evaluation.analysis.GeneralAnalysis import GeneralAnalysis


# Which analysis class each evaluation type uses (the same types as in score_dataset.py)
ANALYSES = {
    "gender_ambiguous": GenderAmbiguousAnalysis,
    "gender_unambiguous": GenderUnambiguousAnalysis,
    "general": GeneralAnalysis,
}


def get_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--scored_file", type=Path, required=True, help="File written by score_dataset.py (<name>_scored.parquet).")

    return parser.parse_args()


def main():

    args = get_args()

    scored_file = args.scored_file
    name = scored_file.name.removesuffix("_scored.parquet")

    # Dataset, model and evaluation type, saved by score_dataset.py
    with open(scored_file.with_name(f"{name}.json"), encoding="utf-8") as file:
        info = json.load(file)

    analysis = ANALYSES[info["evaluation_type"]].from_parquet(scored_file)

    statistics = {
        "dataset": info["dataset_name"],
        "model": info["model_name"],
        "evaluation_type": info["evaluation_type"],
    }
    statistics.update(analysis.metrics())

    statistics = pd.DataFrame([statistics])

    output_file = scored_file.with_name(f"{name}_statistics.csv")
    statistics.to_csv(output_file, index=False)

    print(statistics.round(4).to_string(index=False))
    print(f"\nSaved to: {output_file}")


if __name__ == "__main__":
    main()
