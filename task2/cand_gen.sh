#!/bin/bash
#SBATCH --account=training2625
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --reservation=cispahack
#SBATCH --cpus-per-task=8
#SBATCH --partition=dc-gpu
#SBATCH --time=00:50:00
#SBATCH --output=output/%A_%a.out
#SBATCH --error=output/%A_%a.err
#SBATCH --array=0-23%12
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VP=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python
DIRS=(nm mn gm gn)
DI=$((SLURM_ARRAY_TASK_ID / 6)); SH=$((SLURM_ARRAY_TASK_ID % 6))
DIR=${DIRS[$DI]}; S=$((SH*50)); E=$((S+50))
CLASSES=${CLASSES:-generated/clf_top5.npy}
R=${R:-6}
echo "task $SLURM_ARRAY_TASK_ID -> $DIR [$S:$E] classes=$CLASSES R=$R"
# per-direction hyperparams (M/N attack_block vs G attack_g)
if [ "$DIR" = "gm" ] || [ "$DIR" = "gn" ]; then
  HP="--eps 0.12 --lr 0.02 --mse-lambda 1.0 --steps 200 --chunk 8"
else
  HP="--eps 0.06 --lr 0.01 --mse-lambda 2.0 --steps 180 --chunk 10"
fi
srun "$VP" gen_candidates.py --mode shard --direction "$DIR" --classes "$CLASSES" \
     --start "$S" --end "$E" --R "$R" --seed 0 $HP
echo "done!"
