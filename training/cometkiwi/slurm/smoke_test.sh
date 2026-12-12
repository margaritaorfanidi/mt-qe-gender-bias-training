#!/bin/bash -l
#SBATCH --job-name=cometkiwi_smoke
#SBATCH --account=p201614
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # must equal "devices" in smoke.json
#SBATCH --gpus-per-node=1            # must equal "devices" in smoke.json
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out      # logs/ must exist before sbatch

# Usage (from the project root on MeluXina):
#   mkdir -p logs
#   export HF_TOKEN=...              # only needed the first time (model download)
#   sbatch training/cometkiwi/slurm/smoke_test.sh

PROJECT_DIR=/project/home/p201614/margarita_orfanidi/mt-qe-gender-bias-training
CONFIG_FILE=training/cometkiwi/experiment_configs/smoke.json

cd "$PROJECT_DIR" || exit 1

echo "Node: $(hostname)"
nvidia-smi


# ============================================================
# Python module
# ============================================================

# unbabel-comet 2.2.7 needs numpy<2, which has no wheels for Python >= 3.13
PY_MODULE=$(module -t avail Python 2>&1 | grep -E '^Python/3\.(10|11|12)\.' | sort -V | tail -n 1)

if [ -z "$PY_MODULE" ]; then
    echo "No Python 3.10-3.12 module found. Available:"
    module avail Python
    exit 1
fi

echo "Loading $PY_MODULE"
module load "$PY_MODULE"


# ============================================================
# Virtual environment (created only the first time)
# ============================================================

# The marker file is written only after a successful install,
# so a half-finished install is redone on the next run
if [ ! -f .venv/.installed ]; then
    echo "Creating virtual environment..."
    python -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip || exit 1
    pip install -r requirements.txt || exit 1
    touch .venv/.installed
else
    source .venv/bin/activate
fi

python --version
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"


# ============================================================
# Smoke test
# ============================================================

srun python -m training.cometkiwi.train --config_file "$CONFIG_FILE"
