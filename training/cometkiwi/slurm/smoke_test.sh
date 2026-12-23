#!/bin/bash -l
#SBATCH --job-name=cometkiwi_smoke
#SBATCH --account=p201614
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # must equal "devices" in smoke_test.json
#SBATCH --gpus-per-node=1            # must equal "devices" in smoke_test.json
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

# Once, on the login node, from the project root:
#   /usr/bin/python3.12 -m venv .venv
#   source .venv/bin/activate
#   pip install --no-cache-dir -r requirements.txt
#   mkdir -p logs
#
# Every run:
#   export HF_TOKEN=...
#   sbatch training/cometkiwi/slurm/smoke_test.sh

cd /project/home/p201614/margarita_orfanidi/mt-qe-gender-bias-training
source .venv/bin/activate

python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

srun python -m training.cometkiwi.train --config_file training/cometkiwi/experiment_configs/smoke_test.json
