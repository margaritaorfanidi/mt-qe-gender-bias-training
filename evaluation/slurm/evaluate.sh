#!/bin/bash -l
#SBATCH --job-name=cometkiwi_eval
#SBATCH --account=p201614
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# Scores all evaluation datasets with one model, then computes the main metrics of each.
#
# Usage, from the project root on MeluXina:
#   pretrained model:
#     sbatch evaluation/slurm/evaluate.sh
#   fine-tuned model (path as train.py saves it):
#     sbatch evaluation/slurm/evaluate.sh models/finetuned/baseline/attention_estimator_lr3e-6_1epochs/model.ckpt

CHECKPOINT=$1

cd /project/home/p201614/margarita_orfanidi/mt-qe-gender-bias-training
source .venv/bin/activate

# Print immediately to the log instead of in batches
export PYTHONUNBUFFERED=1

DATA_DIR=data/evaluation_data

# One results folder per model
if [ -z "$CHECKPOINT" ]; then
    OUTPUT_DIR=results/pretrained
    CHECKPOINT_ARG=""
else
    MODEL_DIR=${CHECKPOINT#models/finetuned/}      # baseline/attention_estimator_lr3e-6_1epochs/model.ckpt
    OUTPUT_DIR=results/${MODEL_DIR%/model.ckpt}    # results/baseline/attention_estimator_lr3e-6_1epochs
    CHECKPOINT_ARG="--checkpoint $CHECKPOINT"
fi

echo "Checkpoint: ${CHECKPOINT:-pretrained}"
echo "Results: $OUTPUT_DIR"

# score <file in DATA_DIR> <dataset name> <evaluation type>
score() {
    echo -e "\n===== $2 ($3) ====="
    python -m evaluation.score_dataset \
        --data_file "$DATA_DIR/$1" \
        --dataset_name "$2" \
        --evaluation_type "$3" \
        --metric_name cometkiwi \
        --output_dir "$OUTPUT_DIR" \
        $CHECKPOINT_ARG
}

score gate.parquet                                  GATE                       gender_ambiguous
score mt_geneval_context.parquet                    MT-GenEval-context         gender_ambiguous
score mt_geneval_counterfactual.parquet             MT-GenEval-counterfactual  gender_unambiguous
score mlqe_pe.parquet                               MLQE-PE                    general
score gambit_plus_test_baseline_ambiguous.parquet   Gambit+_baseline           gender_ambiguous
score gambit_plus_test_gendered_unambiguous.parquet Gambit+_gendered           gender_unambiguous
score gambit_plus_test_combined_unambiguous.parquet Gambit+_combined           gender_unambiguous

# Main metrics of each scored file
echo -e "\n===== Statistics ====="
for SCORED_FILE in "$OUTPUT_DIR"/*_scored.parquet; do
    echo
    python -m evaluation.analyze --scored_file "$SCORED_FILE"
done
