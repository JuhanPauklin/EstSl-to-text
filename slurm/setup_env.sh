#!/bin/bash
# One-time setup on the UT HPC login node (needs internet; compute nodes may not have it).
#   bash slurm/setup_env.sh
# Afterwards copy the ERR release to data/err_estsl_v1/ (e.g. scp from your machine).
set -euo pipefail

ENV_NAME=${ENV_NAME:-estsl-unisign}
UNISIGN_DIR=${UNISIGN_DIR:-$HOME/Uni-Sign}
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)

module load miniconda3
eval "$(conda shell.bash hook)"

if ! conda env list | grep -q "^${ENV_NAME} "; then
    conda create -y -n "$ENV_NAME" python=3.11
fi
conda activate "$ENV_NAME"

# torch cu121 wheels run on the A100 and H200 nodes. (The B200 nodes need a CUDA 12.8 build.)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install "transformers==4.40.0" "sentencepiece==0.2.0" "protobuf<5" "einops==0.8.0" \
    "numpy==1.26.4" "sacrebleu==2.6.0" "huggingface_hub[cli]<0.30"

# Uni-Sign model code (only models.py, config.py and stgcn_layers/ are used)
if [ ! -d "$UNISIGN_DIR" ]; then
    git clone https://github.com/ZechengLi19/Uni-Sign.git "$UNISIGN_DIR"
fi

# mT5-base (PyTorch weights + tokenizer only) and the pose-only CSL-News pretraining checkpoint
huggingface-cli download google/mt5-base \
    --include "config.json" "generation_config.json" "pytorch_model.bin" "spiece.model" \
              "special_tokens_map.json" "tokenizer_config.json" \
    --local-dir "$UNISIGN_DIR/pretrained_weight/mt5-base"
huggingface-cli download ZechengLi19/Uni-Sign csl_stage1_weight.pth \
    --local-dir "$UNISIGN_DIR/pretrained_weight"

mkdir -p "$REPO_DIR/outputs/slurm"
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"
echo "Done. Put the ERR data in $REPO_DIR/data/err_estsl_v1/ and run: sbatch slurm/finetune_err.sbatch"
