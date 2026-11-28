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

### Linting and formatting

CI runs these on every push to `main` and on pull requests. Run them locally before pushing:

```bash
ruff check src --fix      # lint
ruff format src           # format (CI runs --check)
```
