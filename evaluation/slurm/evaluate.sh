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
#   CometKiwi without fine-tuning (results in results/cometkiwi/):
#     sbatch evaluation/slurm/evaluate.sh
#   fine-tuned model (path as train.py saves it):
#     sbatch evaluation/slurm/evaluate.sh models/finetuned/en_ambiguous/cometkiwi_attention_estimator_lr3e-6_1epochs_2026-12-23_1530/model.ckpt
#
# Gambit+: a fine-tuned model is scored on the test split of the setup it was trained on
# (the first folder after models/finetuned/); CometKiwi without fine-tuning on all of them.

CHECKPOINT=$1

cd /project/home/p201614/margarita_orfanidi/mt-qe-gender-bias-training
source .venv/bin/activate

# Print immediately to the log instead of in batches
export PYTHONUNBUFFERED=1

DATA_DIR=data/evaluation_data

# One results folder per model
if [ -z "$CHECKPOINT" ]; then
    OUTPUT_DIR=results/cometkiwi                   # CometKiwi without fine-tuning
    CHECKPOINT_ARG=""
    GAMBIT_SETUPS="en_ambiguous en_gendered"
else
    # The part after models/finetuned/ (also when CHECKPOINT is the full path, as train.py prints it)
    MODEL_DIR=${CHECKPOINT#*models/finetuned/}     # en_ambiguous/cometkiwi_attention_estimator_lr3e-6_1epochs_2026-12-23_1530/model.ckpt
    OUTPUT_DIR=results/${MODEL_DIR%/model.ckpt}    # results/en_ambiguous/cometkiwi_attention_estimator_lr3e-6_1epochs_2026-12-23_1530
    CHECKPOINT_ARG="--checkpoint $CHECKPOINT"
    GAMBIT_SETUPS=${MODEL_DIR%%/*}                 # en_ambiguous
fi

echo "Checkpoint: ${CHECKPOINT:-none (CometKiwi without fine-tuning)}"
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

# Gambit+ test of the setup (made by data_preparation/evaluation/gambit_plus/gambit_plus_test.py)
# (en_gendered_noflip has the same test pairs as en_gendered, so it uses that test)
for SETUP in $GAMBIT_SETUPS; do
    TEST_SETUP=$SETUP
    case $SETUP in
        en_ambiguous)       EVALUATION_TYPE=gender_ambiguous ;;
        en_gendered)        EVALUATION_TYPE=gender_unambiguous ;;
        en_gendered_noflip) EVALUATION_TYPE=gender_unambiguous; TEST_SETUP=en_gendered ;;
        *) echo -e "\nNo Gambit+ test for setup $SETUP"; continue ;;
    esac

    score gambit_plus_test_$TEST_SETUP.parquet Gambit+_$TEST_SETUP $EVALUATION_TYPE
done

# Main metrics of each scored file
echo -e "\n===== Statistics ====="
for SCORED_FILE in "$OUTPUT_DIR"/*_scored.parquet; do
    echo
    python -m evaluation.analyze --scored_file "$SCORED_FILE"
done
