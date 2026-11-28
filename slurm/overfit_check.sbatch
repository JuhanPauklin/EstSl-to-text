#!/bin/bash
# Sanity check before the real run: can the model memorise 10 ERR stories?
# Validation runs on the same 10, so chrF should climb far above the full run's. If it
# stays low, something in the pipeline is broken. A 40 GB A100 is enough for this.
#   sbatch slurm/overfit_check.sbatch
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

module load miniconda3
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME:-estsl-unisign}"
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

python scripts/finetune_unisign.py \
    --unisign-dir "$UNISIGN_DIR" \
    --checkpoint "$UNISIGN_DIR/pretrained_weight/csl_stage1_weight.pth" \
    --data-root data/err_estsl_v1 \
    --output-dir "outputs/unisign/overfit_${SLURM_JOB_ID}" \
    --overfit 10 --epochs 60 --eval-every 10 --patience 100 \
    --batch-size 2 --grad-accum 1 --lr 3e-4 --label-smoothing 0 --num-workers 6
