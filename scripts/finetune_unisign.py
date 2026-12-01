"""Fine-tune or evaluate Uni-Sign (pose-only) on Estonian pose/text examples.

Uses Uni-Sign's model code (models.py) but not its training script, so it needs no
DeepSpeed, decord or multi-GPU launcher. Differences from upstream fine_tuning.py:
  * Estonian prompt instead of the fixed Chinese/English one
  * configurable target length (upstream truncates targets at 50 tokens)
  * whole-story frame sampling (stride + even thinning) instead of random frames
  * model selection on validation chrF (sacrebleu, same as the retrieval baseline)

Train (cluster):
  python scripts/finetune_unisign.py --unisign-dir ~/Uni-Sign \
      --checkpoint ~/Uni-Sign/pretrained_weight/csl_stage1_weight.pth \
      --data-root data/err_estsl_v1 --output-dir outputs/unisign_err

Train on the studio sentence clips:
  python scripts/finetune_unisign.py --unisign-dir ~/Uni-Sign \
      --checkpoint ~/Uni-Sign/pretrained_weight/csl_stage1_weight.pth \
      --dataset studio --data-root data/studio_unisign_v1 \
      --output-dir outputs/unisign_studio

Evaluate a fine-tuned checkpoint (works on an 8 GB GPU):
  python scripts/finetune_unisign.py --unisign-dir ~/Uni-Sign --eval-only --split test \
      --checkpoint outputs/unisign_err/best.pt --data-root data/err_estsl_v1 \
      --output-dir outputs/unisign_err_eval
"""

import argparse
import json
import math
import random
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.augmentation import temporal_speed_augment  # noqa: E402
from src.err_data import ERRDataset  # noqa: E402
from src.retrieval import evaluate as text_scores  # noqa: E402
from src.studio_data import StudioDataset  # noqa: E402
from src.unisign_pose import PARTS, pad_batch, part_features, sample_frames  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    io = p.add_argument_group("paths")
    io.add_argument("--unisign-dir", required=True, help="Clone of github.com/ZechengLi19/Uni-Sign")
    io.add_argument("--mt5-path", help="Default: <unisign-dir>/pretrained_weight/mt5-base")
    io.add_argument("--checkpoint", help="Uni-Sign .pth or a best.pt/last.pt from this script")
    io.add_argument(
        "--dataset",
        choices=["err", "studio"],
        default="err",
        help="Dataset format to load (default: err)",
    )
    io.add_argument("--data-root", default="data/err_estsl_v1")
    io.add_argument(
        "--samples",
        help=(
            "Sample manifest; defaults to data-root/samples.jsonl for studio or "
            "the tracked ERR manifest"
        ),
    )
    io.add_argument("--splits", help="ERR split file (ignored for studio data)")
    io.add_argument("--output-dir", required=True)

    d = p.add_argument_group("data")
    d.add_argument("--stride", type=int, default=2, help="Keep every n-th frame (25 fps input)")
    d.add_argument("--max-frames", type=int, default=1024, help="Thin evenly above this")
    d.add_argument("--max-target-tokens", type=int, default=256)
    d.add_argument(
        "--temporal-speed-augmentation",
        action="store_true",
        help="Training only: randomly vary clip speed by 0.9x to 1.1x",
    )
    d.add_argument("--drop-closing", action="store_true", help="Skip 'closing' segments")
    d.add_argument(
        "--min-presenter-fraction",
        type=float,
        default=0.0,
        help="Skip pairs below this presenter_fraction (0 = keep all)",
    )
    d.add_argument(
        "--overfit",
        type=int,
        default=0,
        help="Sanity check: train and validate on the first N training pairs",
    )
    d.add_argument("--num-workers", type=int, default=4)

    t = p.add_argument_group("training")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--grad-accum", type=int, default=2)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument(
        "--pose-lr-scale",
        type=float,
        default=1.0,
        help="Pose encoder learning rate = --lr times this (e.g. 10)",
    )
    t.add_argument(
        "--max-same-text",
        type=int,
        default=0,
        help="Training only: keep at most N pairs with identical text (0 = off)",
    )
    t.add_argument("--warmup-ratio", type=float, default=0.05)
    t.add_argument(
        "--lr-schedule",
        choices=["cosine", "constant"],
        default="cosine",
        help="constant = flat after warmup (useful for overfit checks)",
    )
    t.add_argument(
        "--blind",
        action="store_true",
        help="Diagnostic: zero all pose input. If a normal run is no better than "
        "this, the model is not using the poses",
    )
    t.add_argument("--label-smoothing", type=float, default=0.2)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument(
        "--optimizer",
        choices=["adamw", "adamw8bit"],
        default="adamw",
        help="adamw8bit needs bitsandbytes; saves ~3.5 GB",
    )
    t.add_argument("--grad-checkpointing", action="store_true", help="Less memory, ~30%% slower")
    t.add_argument("--eval-every", type=int, default=2, help="Epochs between validation runs")
    t.add_argument("--patience", type=int, default=6, help="Validation runs without chrF gain")
    t.add_argument("--seed", type=int, default=42)

    g = p.add_argument_group("generation / evaluation")
    g.add_argument("--eval-only", action="store_true")
    g.add_argument("--split", default="test", choices=["train", "val", "test"])
    g.add_argument("--prompt", default="Translate sign language video to Estonian: ")
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.add_argument("--num-beams", type=int, default=4)
    g.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=3,
        help="e.g. 3 blocks 'Ukraina Ukraina Ukraina' loops (0 = off)",
    )
    g.add_argument("--repetition-penalty", type=float, default=1.0)
    g.add_argument("--eval-batch-size", type=int, default=4)
    g.add_argument("--non-strict", action="store_true", help="Allow missing/unexpected keys")
    g.add_argument(
        "--fresh-mt5",
        action="store_true",
        help="Load only the pose encoder from --checkpoint and keep the original "
        "mT5-base (its Chinese-trained decoder is replaced)",
    )
    return p.parse_args()


# ----------------------------------------------------------------------------- data


class PoseExamples(Dataset):
    """Pose/text examples as Uni-Sign part tensors."""

    def __init__(self, examples, stride, max_frames, train, temporal_speed=False):
        self.examples, self.stride, self.max_frames, self.train = (
            examples,
            stride,
            max_frames,
            train,
        )
        self.temporal_speed = temporal_speed

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        sample = self.examples[index]
        keypoints, scores = sample["keypoints"], sample["scores"]
        if self.train and self.temporal_speed:
            keypoints, scores = temporal_speed_augment(
                keypoints, scores, random.uniform(0.9, 1.1)
            )
        count = len(keypoints)
        # Training: random phase inside the stride, so each epoch sees different frames.
        offset = random.randrange(self.stride) if self.train and self.stride > 1 else 0
        idx = sample_frames(count, self.stride, self.max_frames, offset)
        xy = keypoints[idx].astype(np.float32)
        sampled_scores = scores[idx].astype(np.float32)
        valid = np.isfinite(xy).all(axis=-1) & np.isfinite(sampled_scores)
        xy[~valid], sampled_scores[~valid] = 0, 0
        return sample["metadata"]["id"], part_features(xy, sampled_scores), sample["text"]


def collate(batch):
    names, parts, texts = zip(*batch, strict=True)
    arrays, _ = pad_batch(list(parts))
    src = {key: torch.from_numpy(value) for key, value in arrays.items()}
    return list(names), src, list(texts)


def load_split(args, split):
    if args.dataset == "studio":
        examples = StudioDataset(args.data_root, split, samples_path=args.samples)
    else:
        examples = ERRDataset(
            args.data_root,
            split,
            samples_path=args.samples or REPO / "splits/err_v1/samples.jsonl",
            splits_path=args.splits or REPO / "splits/err_v1/splits.json",
        )
    before = len(examples.samples)
    examples.samples = [
        row
        for row in examples.samples
        if not (args.drop_closing and row.get("kind") == "closing")
        and row.get("presenter_fraction", 1.0) >= args.min_presenter_fraction
    ]
    print(f"{split}: {len(examples.samples)} pairs ({before - len(examples.samples)} filtered out)")
    return examples


# ---------------------------------------------------------------------------- model


def build_model(args, device):
    unisign = Path(args.unisign_dir).expanduser().resolve()
    sys.path.insert(0, str(unisign))
    import config  # Uni-Sign's config.py; models.py reads mt5_path from it at import time

    config.mt5_path = str(Path(args.mt5_path or unisign / "pretrained_weight/mt5-base"))
    from models import Uni_Sign

    upstream_args = argparse.Namespace(
        hidden_dim=256, dataset="ERR", rgb_support=False, label_smoothing=args.label_smoothing
    )
    model = Uni_Sign(upstream_args)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
        if args.fresh_mt5:
            # Keep the original multilingual mT5; take only the pose side from the checkpoint.
            state = {k: v for k, v in state.items() if not k.startswith("mt5_model.")}
            result = model.load_state_dict(state, strict=False)
            wrong = [k for k in result.missing_keys if not k.startswith("mt5_model.")]
            if wrong or result.unexpected_keys:
                sys.exit(
                    f"Pose weights did not match: missing {wrong}, "
                    f"unexpected {result.unexpected_keys}"
                )
            print(f"Loaded pose encoder from {args.checkpoint}; mT5 from {config.mt5_path}")
            return finish_model(model, args, device)
        result = model.load_state_dict(state, strict=not args.non_strict)
        print(f"Loaded {args.checkpoint}")
        if args.non_strict:
            print("  missing:", result.missing_keys, "\n  unexpected:", result.unexpected_keys)
    else:
        print("WARNING: no --checkpoint, pose encoder starts from random weights")
    return finish_model(model, args, device)


def finish_model(model, args, device):
    if args.grad_checkpointing:
        model.mt5_model.gradient_checkpointing_enable()
        model.mt5_model.config.use_cache = False
    return model.to(device)


def encoder_inputs(model, src, prompt):
    """Uni-Sign's pose-only forward up to the mT5 inputs (copied from models.py)."""
    features, body = [], None
    for part in model.modes:
        x = model.proj_linear[part](src[part]).permute(0, 3, 1, 2)  # B, C, T, V
        x = model.gcn_modules[part](x)
        if part == "body":
            body = x
        elif part == "left":
            x = x + body[..., -2][..., None].detach()  # left wrist
        elif part == "right":
            x = x + body[..., -1][..., None].detach()  # right wrist
        else:
            x = x + body[..., 0][..., None].detach()  # nose
        x = model.fusion_gcn_modules[part](x)
        features.append(x.mean(-1).transpose(1, 2))  # B, T, C
    pose = model.pose_proj(torch.cat(features, dim=-1) + model.part_para)

    batch = pose.shape[0]
    prefix = model.mt5_tokenizer([prompt] * batch, padding="longest", return_tensors="pt")
    prefix = prefix.to(pose.device)
    prefix_embeds = model.mt5_model.encoder.embed_tokens(prefix["input_ids"]).to(pose.dtype)
    embeds = torch.cat([prefix_embeds, pose], dim=1)
    mask = torch.cat([prefix["attention_mask"], src["attention_mask"]], dim=1)
    return embeds, mask


def to_device(src, device, dtype):
    return {
        key: value.to(device, dtype=dtype if key in PARTS else None, non_blocking=True)
        for key, value in src.items()
    }


def blind(src):
    """Zero every pose part but keep the mask: the model sees only the prompt."""
    return {
        key: value if key not in PARTS else torch.zeros_like(value) for key, value in src.items()
    }


def target_labels(model, texts, args, device):
    target = model.mt5_tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=args.max_target_tokens,
        return_tensors="pt",
    )
    labels = target["input_ids"].to(device)
    labels[labels == model.mt5_tokenizer.pad_token_id] = -100
    return labels


def loss_fn(model, src, texts, args):
    if args.blind:
        src = blind(src)
    embeds, mask = encoder_inputs(model, src, args.prompt)
    labels = target_labels(model, texts, args, embeds.device)
    logits = model.mt5_model(inputs_embeds=embeds, attention_mask=mask, labels=labels).logits
    return torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
        label_smoothing=args.label_smoothing,
    )


def non_latin_share(texts):
    """Share of letters outside the Latin script (should go to ~0 for Estonian output)."""
    letters = [c for t in texts for c in t if c.isalpha()]
    if not letters:
        return 0.0
    return sum("LATIN" not in unicodedata.name(c, "") for c in letters) / len(letters)


@torch.no_grad()
def run_eval(model, loader, args, device, dtype, out_path=None):
    model.eval()
    names, preds, refs = [], [], []
    loss_sum, correct, tokens = 0.0, 0, 0
    for batch_names, src, texts in loader:
        src = to_device(src, device, dtype)
        if args.blind:
            src = blind(src)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            embeds, mask = encoder_inputs(model, src, args.prompt)
            # Teacher-forced loss/accuracy: separates "did it learn" from "does decoding work"
            labels = target_labels(model, texts, args, embeds.device)
            logits = model.mt5_model(
                inputs_embeds=embeds, attention_mask=mask, labels=labels
            ).logits.float()
            keep = labels != -100
            loss_sum += torch.nn.functional.cross_entropy(
                logits[keep], labels[keep], reduction="sum"
            ).item()
            correct += (logits.argmax(-1)[keep] == labels[keep]).sum().item()
            tokens += keep.sum().item()
            out = model.mt5_model.generate(
                inputs_embeds=embeds,
                attention_mask=mask,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                repetition_penalty=args.repetition_penalty,
            )
        preds += model.mt5_tokenizer.batch_decode(out, skip_special_tokens=True)
        refs += texts
        names += batch_names
    preds = [p.strip() for p in preds]
    scores, signatures = text_scores(preds, refs)
    scores["loss"] = loss_sum / max(1, tokens)
    scores["token_acc"] = correct / max(1, tokens)
    scores["non_latin_share"] = non_latin_share(preds)
    scores["empty_predictions"] = sum(not p for p in preds)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            for n, p, r in zip(names, preds, refs, strict=True):
                f.write(
                    json.dumps({"id": n, "prediction": p, "reference": r}, ensure_ascii=False)
                    + "\n"
                )
    model.train()
    return scores, signatures


# ----------------------------------------------------------------------------- main


def make_optimizer(model, args):
    """mT5 at --lr; everything else (the pose encoder) at --lr * --pose-lr-scale."""
    buckets = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        side = "text" if name.startswith("mt5_model.") else "pose"
        decay = not (param.ndim < 2 or "norm" in name.lower())
        buckets.setdefault((side, decay), []).append(param)
    groups = [
        {
            "params": params,
            "side": side,
            "lr": args.lr * (args.pose_lr_scale if side == "pose" else 1.0),
            "weight_decay": args.weight_decay if decay else 0.0,
        }
        for (side, decay), params in buckets.items()
    ]
    if args.optimizer == "adamw8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(groups, lr=args.lr, eps=1e-9)
    return torch.optim.AdamW(groups, lr=args.lr, eps=1e-9)


def cap_repeated_texts(samples, limit, seed):
    """Keep at most `limit` training pairs per identical (normalised) text."""
    rng = random.Random(seed)
    groups = {}
    for row in samples:
        groups.setdefault(" ".join(row["text"].lower().split()), []).append(row)
    kept = []
    for rows in groups.values():
        kept += rows if len(rows) <= limit else rng.sample(rows, limit)
    top = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:3]
    print(
        f"--max-same-text {limit}: {len(samples)} -> {len(kept)} training pairs; most repeated:",
        "; ".join(f"{len(rows)}x '{text[:40]}'" for text, rows in top),
    )
    return sorted(kept, key=lambda row: row["id"])


def log(output, record):
    print(json.dumps(record, ensure_ascii=False))
    with open(output / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    name = f"args_eval_{args.split}.json" if args.eval_only else "args.json"
    (output / name).write_text(json.dumps(vars(args), indent=2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Capability check, not is_bf16_supported(): newer torch reports True for emulated bf16.
    if device.type == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        sys.exit(
            "This GPU has no bf16 support (e.g. V100). mT5 is unstable in fp16; use an "
            "Ampere or newer GPU (A100, H200, RTX 30xx/40xx)."
        )
    if device.type == "cpu":
        print("WARNING: no GPU found, this will be very slow")
    model = build_model(args, device)

    def loader(split_data, train, batch_size):
        return DataLoader(
            PoseExamples(
                split_data,
                args.stride,
                args.max_frames,
                train,
                temporal_speed=args.temporal_speed_augmentation,
            ),
            batch_size=batch_size,
            shuffle=train,
            num_workers=args.num_workers,
            collate_fn=collate,
            pin_memory=device.type == "cuda",
            drop_last=False,
            persistent_workers=args.num_workers > 0,
        )

    if args.eval_only:
        model.to(torch.bfloat16)  # inference only: half the memory
        data = load_split(args, args.split)
        scores, signatures = run_eval(
            model,
            loader(data, False, args.eval_batch_size),
            args,
            device,
            torch.bfloat16,
            output / f"predictions_{args.split}.jsonl",
        )
        log(output, {"split": args.split, **scores, "signatures": signatures})
        return

    train_data = load_split(args, "train")
    val_data = load_split(args, "val")
    if args.max_same_text:
        train_data.samples = cap_repeated_texts(train_data.samples, args.max_same_text, args.seed)
    if args.overfit:
        train_data.samples = train_data.samples[: args.overfit]
        val_data.samples = list(train_data.samples)
        print(f"Overfit check on {args.overfit} training pairs")

    lengths = [len(model.mt5_tokenizer(r["text"])["input_ids"]) for r in train_data.samples]
    print(
        f"target tokens: median {int(np.median(lengths))}, max {max(lengths)}, "
        f"{sum(n > args.max_target_tokens for n in lengths)} truncated at "
        f"{args.max_target_tokens}"
    )

    train_loader = loader(train_data, True, args.batch_size)
    val_loader = loader(val_data, False, args.eval_batch_size)
    optimizer = make_optimizer(model, args)
    steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup = int(args.warmup_ratio * steps)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        if args.lr_schedule == "constant":
            return 1.0
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best, stale, step = -1.0, 0, 0
    model.train()
    for epoch in range(1, args.epochs + 1):
        start, total, count = time.time(), 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for i, (_, src, texts) in enumerate(train_loader):
            src = to_device(src, device, torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_fn(model, src, texts, args)
            if not torch.isfinite(loss):
                sys.exit(f"Non-finite loss at epoch {epoch}, batch {i}")
            (loss / args.grad_accum).backward()
            total, count = total + loss.item(), count + 1
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
        record = {
            "epoch": epoch,
            "step": step,
            "train_loss": total / max(1, count),
            "lr": next(g["lr"] for g in optimizer.param_groups if g["side"] == "text"),
            "lr_pose": next(g["lr"] for g in optimizer.param_groups if g["side"] == "pose"),
            "seconds": round(time.time() - start),
        }
        if device.type == "cuda":
            record["max_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            torch.save({"model": model.state_dict(), "epoch": epoch}, output / "last.pt")
            scores, _ = run_eval(
                model,
                val_loader,
                args,
                device,
                torch.float32,
                output / f"predictions_val_epoch{epoch}.jsonl",
            )
            record.update({f"val_{k}": v for k, v in scores.items()})
            if scores["chrF"] > best:
                best, stale = scores["chrF"], 0
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch, "val_chrF": best},
                    output / "best.pt",
                )
                record["saved_best"] = True
            else:
                stale += 1
        log(output, record)
        if stale >= args.patience:
            print(f"No validation chrF gain in {stale} evaluations, stopping")
            break
    print(f"Best validation chrF {best:.2f}; checkpoint {output / 'best.pt'}")


if __name__ == "__main__":
    main()