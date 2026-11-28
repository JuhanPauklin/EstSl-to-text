#!/bin/bash
# Sanity check: can the model memorise N training stories? Validation runs on the same N.
# Healthy: train_loss and val_loss fall towards ~0.1-0.5, val_token_acc climbs past ~0.9,
# predictions reproduce the references. Defaults: 10 stories, constant lr 1e-4.
#   sbatch slurm/overfit_check.sbatch
#   sbatch --export=ALL,N=1 slurm/overfit_check.sbatch                    # one story
#   sbatch --export=ALL,EXTRA_ARGS=--blind slurm/overfit_check.sbatch     # poses hidden
#SBATCH --job-name=unisign-overfit
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm/%x-%j.out
set -euo pipefail

UNISIGN_DIR=${UNISIGN_DIR:-$HOME/Uni-Sign}
N=${N:-10}
LR=${LR:-1e-4}
EPOCHS=${EPOCHS:-200}
EVAL_EVERY=${EVAL_EVERY:-25}
EXTRA_ARGS=${EXTRA_ARGS:-}

module load miniconda3
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME:-estsl-unisign}"
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

python scripts/finetune_unisign.py \
    --unisign-dir "$UNISIGN_DIR" \
    --checkpoint "$UNISIGN_DIR/pretrained_weight/csl_stage1_weight.pth" \
    --data-root data/err_estsl_v1 \
    --output-dir "outputs/unisign/overfit_n${N}_${SLURM_JOB_ID}" \
    --overfit "$N" --epochs "$EPOCHS" --eval-every "$EVAL_EVERY" --patience 1000 \
    --batch-size 2 --grad-accum 1 --lr "$LR" --lr-schedule constant --warmup-ratio 0.02 \
    --label-smoothing 0 --stride 2 --num-workers 6 \
    $EXTRA_ARGS
