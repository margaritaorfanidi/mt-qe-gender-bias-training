"""Score a dataset with a QE model (the GPU step of the evaluation).

Writes two files to --output_dir, named <dataset_name>_<model_id>_<evaluation_type>:
    ..._scored.parquet   the dataset with the model scores added
                         (gender_ambiguous / gender_unambiguous: masc_score, fem_score
                          general: predicted_score)
    ....json             which model, checkpoint and dataset were scored

Run from the project root:
    python -m evaluation.score_dataset --data_file data/evaluation_data/gate.parquet \
        --evaluation_type gender_ambiguous --dataset_name GATE --metric_name cometkiwi --output_dir results
"""

import argparse
from pathlib import Path

import torch

from config import HF_CACHE_DIR

from qe_metrics.CometKiwiQEMetric import CometKiwiQEMetric
from qe_metrics.MetricXQEMetric import MetricXQEMetric
from qe_metrics.QEMetricType import QEMetricType

from evaluation.eval_datasets.GenderAmbiguousDataset import GenderAmbiguousDataset
from evaluation.eval_datasets.GenderUnambiguousDataset import GenderUnambiguousDataset
from evaluation.eval_datasets.GeneralDataset import GeneralDataset

from evaluation.scorers.GenderScorer import GenderScorer
from evaluation.scorers.GeneralScorer import GeneralScorer

from evaluation.save_results import save_experiment_json


QE_METRIC_REGISTRY = {
    QEMetricType.COMET_KIWI: CometKiwiQEMetric,
    QEMetricType.METRICX_24: MetricXQEMetric,
}

# Which dataset and scorer classes each evaluation type uses
EVALUATION_TYPES = {
    "gender_ambiguous": (GenderAmbiguousDataset, GenderScorer),
    "gender_unambiguous": (GenderUnambiguousDataset, GenderScorer),
    "general": (GeneralDataset, GeneralScorer),
}


def get_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data_file", type=Path, required=True, help="Path to the parquet dataset.")
    parser.add_argument("--evaluation_type", type=str, choices=list(EVALUATION_TYPES), required=True, help="gender_ambiguous / gender_unambiguous (masc/fem pairs; unambiguous also needs source_gender) or general (one translation per row).")
    parser.add_argument("--dataset_name", type=str, required=True, help="Dataset name, e.g. MLQE-PE, GATE, Gambit+.")
    parser.add_argument("--metric_name", type=QEMetricType, choices=list(QEMetricType), required=True, help="QE metric to use.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional fine-tuned model checkpoint. If omitted, the model without fine-tuning is used.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory to save the scored dataset.")

    return parser.parse_args()


# Return the available gpu
def get_gpu():

    if torch.cuda.is_available():
        gpus = 1
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        gpus = 0
        print("Using CPU")

    return gpus


# Load the model we want to score with
def load_metric(metric_type, checkpoint=None):

    qe_metric_class = QE_METRIC_REGISTRY[metric_type]

    if checkpoint is not None:

        if not checkpoint.exists():
            raise FileNotFoundError(f"Model checkpoint not found:\n{checkpoint}")

        print(f"\nLoading finetuned (checkpoint):\n{checkpoint}")

        qe_metric = qe_metric_class.load_from_checkpoint(checkpoint)

        # train.py saves every model as FINETUNED_DIR/<setup>/<experiment_name>_<date>_<time>/model.ckpt,
        # so the file name is always "model": the two folders tell the models apart
        model_id = f"{checkpoint.parent.parent.name}_{checkpoint.parent.name}"

    else:

        print(f"\nLoading {metric_type.value} without fine-tuning...")

        # Same folder as training, so the model already downloaded there is reused
        qe_metric = qe_metric_class.load_from_pretrained(saving_directory=HF_CACHE_DIR)
        model_id = metric_type.value

    return qe_metric, model_id


def main():

    args = get_args()

    if not args.data_file.is_file():
        raise FileNotFoundError(f"Dataset not found:\n{args.data_file}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load the dataset first: a missing column fails here, before the model is loaded
    print("\nLoading dataset...")

    dataset_class, scorer_class = EVALUATION_TYPES[args.evaluation_type]

    dataset = dataset_class.from_parquet(args.data_file)

    gpus = get_gpu()

    metric, model_id = load_metric(
        metric_type=args.metric_name,
        checkpoint=args.checkpoint,
    )

    scorer = scorer_class(
        metric=metric,
        dataset=dataset,
        batch_size=args.batch_size,
        gpus=gpus,
    )

    result = scorer.score()

    # Output files
    experiment_name = f"{args.dataset_name}_{model_id}_{args.evaluation_type}"

    parquet_file = args.output_dir / f"{experiment_name}_scored.parquet"
    json_file = args.output_dir / f"{experiment_name}.json"

    result.to_parquet(parquet_file, index=False)

    save_experiment_json(
        output_file=json_file,
        experiment_name=experiment_name,
        metric_name=args.metric_name.value,
        model_name=model_id,
        dataset_name=args.dataset_name,
        evaluation_type=args.evaluation_type,
        checkpoint=args.checkpoint,
    )

    print(f"\nModel: {model_id}")
    print(f"Dataset: {args.dataset_name}")
    print(f"Evaluation type: {args.evaluation_type}")
    print(f"Rows: {len(result):,}")
    print(f"\nScored dataset saved to:\n{parquet_file}")
    print(f"\nInfo saved to:\n{json_file}")


if __name__ == "__main__":
    main()
