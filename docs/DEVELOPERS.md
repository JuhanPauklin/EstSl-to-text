# Developer documentation

### Project structure

```
data/               # not commited.
docs/
  - DEVELOPERS.md   # Overview for other teammates. Examples of commands
notebooks/          # .ipynb files
outputs/            # saved models, figures,
                    # slurm job logs (logs not commited!)
presentations/      # interim and final presentation report, slides (?)
src/                # source code
```

### Installing dependencies

```bash
pip install -e ".[dev, dl]"
```

It is suggested to use Python's virtual environments.
In VCS
```
>Python: select interpreter
+ create virtual Environment...
Quick Create
```
Then you can use 
```
.\.venv\Scripts\activate
```
to activate the venv and keep packages organized to your project.
```
deactivate
```
### Fine-tuning Uni-Sign on ERR (UT HPC)

`scripts/finetune_unisign.py` trains and evaluates on one GPU. It imports Uni-Sign's
`models.py` but not its DeepSpeed training script.

```bash
# once, on the login node (installs the env, clones Uni-Sign, downloads mT5 + checkpoint)
bash slurm/setup_env.sh
# copy the ERR release to data/err_estsl_v1/, then:
sbatch slurm/overfit_check.sbatch   # must memorise 10 stories first
sbatch slurm/finetune_err.sbatch    # real run, then test-set evaluation
squeue -u $USER                     # job status; logs in outputs/slurm/
```

Results go to `outputs/unisign/<run>/`: `log.jsonl` (loss, val chrF/BLEU per evaluation),
`predictions_*.jsonl`, `best.pt` (best validation chrF) and `last.pt`.
Needs an Ampere-or-newer GPU (A100/H200, RTX 30xx) because training runs in bf16.

Evaluate locally (8 GB GPU is enough for inference, not for training):

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.40.0 sentencepiece==0.2.0 "protobuf<5" einops==0.8.0 sacrebleu==2.6.0
python scripts/finetune_unisign.py --unisign-dir ../Uni-Sign --eval-only --split test ^
    --checkpoint outputs/unisign/<run>/best.pt --data-root data/err_estsl_v1 ^
    --output-dir outputs/unisign/<run>_local --num-workers 2
```

Copy `best.pt` from the cluster and the `mt5-base` folder into `../Uni-Sign/pretrained_weight/`
(the script reads the tokenizer and config from there). On Linux/macOS use `\` instead of `^`.

### Extracting Uni-Sign poses from the studio videos

The studio `data/video/` directory contains one primary video clip per sentence,
named `<recording-id>_<zero-based-index>.mp4`, plus `_dark` and `_white` variants.
The extractor uses the primary clip paired by the sentence annotation's `video`
and one-based `index`; it does not use the original-recording frame bounds to
crop these already segmented clips.

Install the optional studio-pose dependencies in the active environment:

```bash
pip install -e ".[studio-pose]"
```

For GPU extraction, install an `onnxruntime-gpu` build compatible with the
machine's CUDA environment. CPU extraction is available with `--device cpu`.

Run a short smoke test first, then extract all 242 clips:

```bash
python scripts/extract_studio_poses.py --unisign-dir "$HOME/Uni-Sign" \
    --device cuda --limit 3 --output-dir data/studio_unisign_smoke
python scripts/extract_studio_poses.py --unisign-dir "$HOME/Uni-Sign" --device cuda
```

The default output is `data/studio_unisign_v1/`: one `.npz` per sentence under
`poses/`, plus `samples.jsonl` containing targets, split assignments, source
video names, and annotation metadata. Each archive stores normalized
`keypoints` shaped `[frames, 133, 2]`, `scores` shaped `[frames, 133]`, local
frame indices, and timestamps. Frame counts must match the annotation before
the sample is accepted. `_dark` and `_white` variants are deliberately excluded
to avoid duplicate training examples.

The Uni-Sign trainer accepts this manifest with `--dataset studio`; it defaults
to `data-root/samples.jsonl` and reads the split from each row:

```bash
python scripts/finetune_unisign.py --unisign-dir "$HOME/Uni-Sign" \
    --checkpoint "$HOME/Uni-Sign/pretrained_weight/csl_stage1_weight.pth" \
    --dataset studio --data-root data/studio_unisign_v1 \
    --output-dir outputs/unisign/studio_overfit --overfit 10 \
    --epochs 20 --eval-every 1 --num-workers 2
```

`--overfit 10` is a pipeline sanity check, not a validation result: it trains
and validates on the same first 10 training examples. Remove it for the full
train/validation run.

For HPC training, copy `data/studio_unisign_v1/` to the same path in the
repository checkout on the cluster, then submit:

```bash
sbatch slurm/finetune_studio.sbatch
```

The job trains on the manifest's train split, selects by validation chrF, and
evaluates the held-out test split. Override values such as `LR`, `EPOCHS`, or
`RUN_NAME` with `sbatch --export=ALL,LR=3e-4 slurm/finetune_studio.sbatch`.
To try mild temporal speed augmentation on training examples only, submit with
`sbatch --export=ALL,EXTRA_ARGS=--temporal-speed-augmentation slurm/finetune_studio.sbatch`.
It resamples each selected training sequence at a random speed from 0.9x to
1.1x; validation and test sequences remain unchanged.

### Linting and formatting

CI runs these on every push to `main` and on pull requests. Run them locally before pushing:

```bash
ruff check src --fix      # lint
ruff format src           # format (CI runs --check)
```
