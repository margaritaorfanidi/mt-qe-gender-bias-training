#!/bin/bash -l
#SBATCH --job-name=metricx_eval
#SBATCH --account=p201614
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# Scores all evaluation datasets with MetricX-24 without fine-tuning, then computes the
# main metrics of each. The results go to results/metricx24/.
# It uses its own environment (.venv-metricx, from metricx/requirements.txt) and the
# metricx repo (https://github.com/google-research/metricx) in external/metricx.
#
# Usage, from the project root on MeluXina:
#     sbatch metricx/evaluate.sh

cd /project/home/p201614/margarita_orfanidi/mt-qe-gender-bias-training
source .venv-metricx/bin/activate

# The model class of MetricX is in the metricx repo
export PYTHONPATH="$PWD/external/metricx"

# Print immediately to the log instead of in batches
export PYTHONUNBUFFERED=1

DATA_DIR=data/evaluation_data
OUTPUT_DIR=results/metricx24

# score <file in DATA_DIR> <dataset name> <evaluation type>
score() {
    echo -e "\n===== $2 ($3) ====="
    python -m evaluation.score_dataset \
        --data_file "$DATA_DIR/$1" \
        --dataset_name "$2" \
        --evaluation_type "$3" \
        --metric_name metricx24 \
        --output_dir "$OUTPUT_DIR"
}

score gate.parquet                          GATE                       gender_ambiguous
score mt_geneval_context.parquet            MT-GenEval-context         gender_ambiguous
score mt_geneval_counterfactual.parquet     MT-GenEval-counterfactual  gender_unambiguous
score mlqe_pe.parquet                       MLQE-PE                    general
score gambit_plus_test_en_ambiguous.parquet Gambit+_en_ambiguous       gender_ambiguous
score gambit_plus_test_en_gendered.parquet  Gambit+_en_gendered        gender_unambiguous

# Main metrics of each scored file
echo -e "\n===== Statistics ====="
for SCORED_FILE in "$OUTPUT_DIR"/*_scored.parquet; do
    echo
    python -m evaluation.analyze --scored_file "$SCORED_FILE"
done
