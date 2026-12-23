#!/bin/bash -l
#SBATCH --job-name=cometkiwi_train
#SBATCH --account=p201614
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # one task; Lightning starts one process per GPU itself
#SBATCH --gpus-per-node=1            # must equal "devices" in the config
#SBATCH --cpus-per-task=8            # 8 per GPU process
#SBATCH --time=02:00:00             # one epoch takes less than 30 min; a short limit starts sooner in the queue
#SBATCH --output=logs/%x_%j.out

# Usage, from the project root on MeluXina:
#   sbatch training/cometkiwi/slurm/train.sh training/cometkiwi/experiment_configs/en_ambiguous_attention_estimator.json

CONFIG_FILE=$1

if [ -z "$CONFIG_FILE" ]; then
    echo "Usage: sbatch training/cometkiwi/slurm/train.sh <config_file>"
    exit 1
fi

cd /project/home/p201614/margarita_orfanidi/mt-qe-gender-bias-training
source .venv/bin/activate

# Print immediately to the log instead of in batches
export PYTHONUNBUFFERED=1

echo "Config: $CONFIG_FILE"
cat "$CONFIG_FILE"

# Lightning ignores Slurm when the job name is "interactive", so it starts the
# GPU processes itself and each one sees all the GPUs (needed with more than one GPU;
# with one GPU it changes nothing).
export SLURM_JOB_NAME=interactive
python -m training.cometkiwi.train --config_file "$CONFIG_FILE"
