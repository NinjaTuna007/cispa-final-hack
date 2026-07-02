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
#SBATCH --array=0-11

# Task 2 (MGI) step-3: sharded STE Δ attack across GPUs.
# Tasks 0..5  = M->N shards (50 imgs each); tasks 6..11 = N->M shards.
# Every image is an independent per-image optimization, so shards are exact.
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV_PY=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python

K=6           # shards per direction
SHARD=50      # images per shard (6*50 = 300)
TID=$SLURM_ARRAY_TASK_ID
if [ "$TID" -lt "$K" ]; then WHICH=mn; IDX=$TID; else WHICH=nm; IDX=$((TID - K)); fi
START=$((IDX * SHARD))
END=$((START + SHARD))

echo "array task $TID -> $WHICH [$START:$END]"
srun "$VENV_PY" delta_attack.py --mode shard --which "$WHICH" --start "$START" --end "$END" --chunk 12
echo "done!"
