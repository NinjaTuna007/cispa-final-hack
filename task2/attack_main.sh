#!/bin/bash
#SBATCH --account=training2625
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --reservation=cispahack
#SBATCH --cpus-per-task=8
#SBATCH --partition=dc-gpu
#SBATCH --time=01:00:00
#SBATCH --output=output/%j.out
#SBATCH --error=output/%j.err

# Task 2 (MGI) step-3: STE Δ attack. Pass the python args after the script name,
# e.g.  sbatch attack_main.sh delta_attack.py --mode verify
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV_PY=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python
srun "$VENV_PY" "$@"
echo "done!"
