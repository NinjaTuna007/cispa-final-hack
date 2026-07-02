#!/bin/bash
#SBATCH --account=training2625
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --reservation=cispahack
#SBATCH --cpus-per-task=8
#SBATCH --partition=dc-gpu
#SBATCH --time=00:40:00
#SBATCH --output=output/%A_%a.out
#SBATCH --error=output/%A_%a.err
#SBATCH --array=0-5
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VP=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python
S=$((SLURM_ARRAY_TASK_ID*150)); E=$((S+150))
srun "$VP" gen_candidates.py --mode classes --start $S --end $E --K 5
