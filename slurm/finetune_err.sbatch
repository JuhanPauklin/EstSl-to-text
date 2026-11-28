#!/bin/bash
# Fine-tune Uni-Sign on the ERR stories. Submit from the repo root:
#   sbatch slurm/finetune_err.sbatch
# Override settings without editing, e.g.:
#   sbatch --export=ALL,RUN_NAME=lr3e-4,LR=3e-4 slurm/finetune_err.sbatch
#SBATCH --job-name=unisign-err
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x-%j.out
# A100 40 GB node instead: --gres=gpu:a100-40g:1 and BATCH_SIZE=2 GRAD_ACCUM=4.
# Do not use the V100 ("tesla") nodes: no bf16, and mT5 is unstable in fp16.
set -euo pipefail

ENV_NAME=${ENV_NAME:-estsl-unisign}
UNISIGN_DIR=${UNISIGN_DIR:-$HOME/Uni-Sign}
CHECKPOINT=${CHECKPOINT:-$UNISIGN_DIR/pretrained_weight/csl_stage1_weight.pth}
RUN_NAME=${RUN_NAME:-err_stage1_${SLURM_JOB_ID}}
EPOCHS=${EPOCHS:-40}
BATCH_SIZE=${BATCH_SIZE:-4}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LR=${LR:-1e-4}
STRIDE=${STRIDE:-2}
MAX_FRAMES=${MAX_FRAMES:-1024}
EXTRA_ARGS=${EXTRA_ARGS:-}

module load miniconda3
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "Job $SLURM_JOB_ID on $(hostname), run $RUN_NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/finetune_unisign.py \
    --unisign-dir "$UNISIGN_DIR" \
    --checkpoint "$CHECKPOINT" \
    --data-root data/err_estsl_v1 \
    --output-dir "outputs/unisign/$RUN_NAME" \
    --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --lr "$LR" \
    --stride "$STRIDE" --max-frames "$MAX_FRAMES" \
    --num-workers $((SLURM_CPUS_PER_TASK - 2)) \
    $EXTRA_ARGS

# Final numbers on the held-out ERR test episodes, from the best validation checkpoint
python scripts/finetune_unisign.py \
    --unisign-dir "$UNISIGN_DIR" --eval-only --split test \
    --checkpoint "outputs/unisign/$RUN_NAME/best.pt" \
    --data-root data/err_estsl_v1 --output-dir "outputs/unisign/$RUN_NAME" \
    --stride "$STRIDE" --max-frames "$MAX_FRAMES" $EXTRA_ARGS
