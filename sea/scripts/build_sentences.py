"""Build a sentence-level ERR EstSL release with SEA (segment + align, no embeddings).

With no options it rebuilds err_estsl_v2 from data/err_estsl_v1 into data/err_estsl_v2.
To add newly extracted episodes:

    python sea\\scripts\\build_sentences.py --episodes-dir data\\err_estsl_v1\\episodes ^
        --episodes-dir C:\\err_pipeline\\output\\lightweight --out data\\err_estsl_v3

Per episode:
  1. RTMPose chunks -> MediaPipe-layout .pose      (rtmpose_to_holistic_pose.py)
  2. SEA segmenter E4s-1, b=30 o=50               (pose_to_segments)
  3. programme cues (stories.json cue_ids) merged, within each story, until the text ends
     with . ? or ! (optionally followed by closing quotes/brackets) -> input .vtt
  4. SEA align.py --similarity_measure none with the README's BOBSL parameters, one run per story
  5. write episode files + samples.jsonl + splits.json

Splits: episodes listed in --splits keep their split (v1's 11 val / 11 test stay fixed);
every other episode goes to --new-split (default train), so new data only grows training.
Intermediate files in v2_work/ are reused, so v1 episodes are not converted or segmented again.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pympi

ROOT = Path(__file__).resolve().parents[1]  # sea/ (SEA clone, .venv and v2_work live here)
DATA = ROOT.parent / "data"
V1 = DATA / "err_estsl_v1"
WORK = ROOT / "v2_work"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
P2S = ROOT / ".venv" / "Scripts" / "pose_to_segments.exe"
SEG_SUB = "E4s-1_30_50"
SENT_END = re.compile(r"[.?!][\"'»”’)\]]*$")
ALIGN_PARAMS = ["--dp_duration_penalty_weight", "1", "--dp_gap_penalty_weight", "5", "--dp_max_gap", "10",
                "--dp_window_size", "50", "--sign-b-threshold", "30", "--sign-o-threshold", "50",
                "--pr_subs_delta_bias_start", "2.6", "--pr_subs_delta_bias_end", "2.1",
                "--similarity_measure", "none"]


def ts(t):
    h, rem = divmod(max(t, 0.0), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def merge_sentences(stories_doc):
    cues = {c["id"]: c for c in stories_doc["cues"]}
    out = []
    for st in stories_doc["stories"]:
        buf = []

        def flush(terminal):
            if not buf:
                return
            out.append({
                "story_id": st["id"], "story_number": st["number"], "kind": st["kind"],
                "cue_ids": [c["id"] for c in buf],
                "text": " ".join(" ".join(c["text"].split()) for c in buf),
                "subtitle_start": buf[0]["start"], "subtitle_end": buf[-1]["end"],
                "terminal_punctuation": terminal,
                "story_flags": st["flags"], "story_window": (st["start"], st["end"]),
            })
            buf.clear()

        for cid in st["cue_ids"]:
            buf.append(cues[cid])
            if SENT_END.search(cues[cid]["text"].strip()):
                flush(True)
        flush(False)
    return out


def write_vtt(path, items, start_key, end_key):
    lines = ["WEBVTT", ""]
    for i, it in enumerate(items, 1):
        lines += [str(i), f"{ts(it[start_key])} --> {ts(it[end_key])}", it["text"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def read_vtt_times(path):
    times = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "-->" in line:
            a, b = [x.strip().split()[0] for x in line.split("-->")]
            times.append(tuple(sum(float(p) * 60 ** i for i, p in enumerate(reversed(x.split(":")))) for x in (a, b)))
    return times


def run(cmd, log, cwd=None):
    with open(log, "w", encoding="utf-8") as fh:
        r = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(f"failed ({r.returncode}): see {log}")


def find_episodes(dirs):
    """Completed episodes (complete.json present) from each folder; first folder wins on duplicates."""
    found = {}
    for d in dirs:
        for p in sorted(Path(d).iterdir()):
            if p.is_dir() and (p / "complete.json").exists() and (p / "stories.json").exists():
                found.setdefault(p.name, p)
    return found


def assign_splits(ids, splits_doc, new_split):
    split_of = {e: s for s, es in splits_doc["episodes"].items() for e in es}
    return {vid: split_of.get(vid, new_split) for vid in ids}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", action="append", type=Path,
                    help="Folder with one sub-folder per episode; repeat for several. Default: v1 episodes")
    ap.add_argument("--splits", type=Path, default=V1 / "splits.json",
                    help="Episode split to keep (default: v1's)")
    ap.add_argument("--new-split", choices=["train", "val", "test"], default="train",
                    help="Split for episodes not in --splits")
    ap.add_argument("--out", type=Path, default=DATA / "err_estsl_v2")
    ap.add_argument("--version", help="Release name; default: the --out folder name")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out_root = a.out.resolve()
    version = a.version or out_root.name
    sources = find_episodes(a.episodes_dir or [V1 / "episodes"])
    ids = sorted(sources)
    if a.only:
        ids = [i for i in ids if i in a.only]
    if not ids:
        raise SystemExit("No completed episodes found")
    splits = json.loads(a.splits.read_text(encoding="utf-8"))
    split_of = assign_splits(ids, splits, a.new_split)
    new = [vid for vid in ids if vid not in {e for es in splits["episodes"].values() for e in es}]
    print(f"{len(ids)} episodes ({len(new)} not in {a.splits.name} -> {a.new_split})", flush=True)

    for d in ["poses", "seg", "subs", "aligned", "logs", "subs_episode"]:
        (WORK / d).mkdir(parents=True, exist_ok=True)
    sentences, units = {}, []
    for vid in ids:
        ep = sources[vid]
        pose = WORK / "poses" / f"{vid}.pose"
        gate = WORK / "poses" / f"{vid}_presenter.json"
        if not pose.exists():
            run([PY, "-I", ROOT / "scripts" / "rtmpose_to_holistic_pose.py", ep, pose,
                 "--presenter-gate", "--gate-json", gate], WORK / "logs" / f"convert_{vid}.txt")
        eaf = WORK / "seg" / SEG_SUB / f"{vid}.eaf"
        eaf.parent.mkdir(parents=True, exist_ok=True)
        if not eaf.exists():
            run([P2S, "--no-pose-link", "--model=model_E4s-1.pth", f"--pose={pose}", f"--elan={eaf}",
                 "--sign-b-threshold", "30", "--sign-o-threshold", "50"], WORK / "logs" / f"seg_{vid}.txt")
        doc = json.loads((ep / "stories.json").read_text(encoding="utf-8"))
        sents = merge_sentences(doc)
        write_vtt(WORK / "subs_episode" / f"{vid}.vtt", sents, "subtitle_start", "subtitle_end")
        sentences[vid] = sents
        # One SEA unit per story: only SIGN segments inside the story window, only that
        # story's sentences. Stops a story's first sentence absorbing the previous story's signs.
        full = pympi.Elan.Eaf(str(eaf))
        signs = full.get_annotation_data_for_tier("SIGN")
        for sn in sorted({s["story_number"] for s in sents}):
            ss = [s for s in sents if s["story_number"] == sn]
            w0, w1 = ss[0]["story_window"]
            uid = f"{vid}__{sn:02d}"
            sub = pympi.Elan.Eaf()
            sub.add_tier("SIGN")
            for a0, a1, *_ in signs:
                if a0 >= w0 * 1000 and a1 <= w1 * 1000:
                    sub.add_annotation("SIGN", a0, a1)
            sub_path = WORK / "seg" / SEG_SUB / f"{uid}.eaf"
            sub_path.unlink(missing_ok=True)  # else pympi renames it to .bak, and fails once a .bak exists
            sub.to_file(str(sub_path))
            write_vtt(WORK / "subs" / f"{uid}.vtt", ss, "subtitle_start", "subtitle_end")
            units.append(uid)
        print(f"{vid}: {len(sents)} sentences", flush=True)

    ids_file = WORK / "ids.txt"
    ids_file.write_text("\n".join(units) + "\n", encoding="utf-8")
    run([PY, "align.py", "--overwrite", "--mode=inference", "--video_ids", ids_file, "--num_workers=1",
         *ALIGN_PARAMS, "--segmentation_dir", WORK / "seg", "--pr_sub_path", WORK / "subs",
         "--gt_sub_path", WORK / "no_gt", "--save_dir", WORK / "aligned"],
        WORK / "logs" / "align.txt", cwd=ROOT / "SEA")

    # ---- write release ----
    (out_root / "episodes").mkdir(parents=True, exist_ok=True)
    all_samples = []
    for vid in ids:
        sents = sentences[vid]
        times = []
        for sn in sorted({s["story_number"] for s in sents}):
            t = read_vtt_times(WORK / "aligned" / f"{vid}__{sn:02d}.vtt")
            n_in = sum(1 for s in sents if s["story_number"] == sn)
            if len(t) != n_in:
                raise RuntimeError(f"{vid} story {sn}: {n_in} sentences in, {len(t)} cues out")
            times += t
        ep_meta = json.loads((sources[vid] / "complete.json").read_text(encoding="utf-8"))
        fps = json.loads((sources[vid] / "config.json").read_text(encoding="utf-8"))["fps"]
        n_frames = ep_meta["frames"]
        out_dir = out_root / "episodes" / vid
        out_dir.mkdir(exist_ok=True)
        presenter = json.loads((WORK / "poses" / f"{vid}_presenter.json").read_text(encoding="utf-8"))["presenter"]
        rows = []
        for i, (s, (t0, t1)) in enumerate(zip(sents, times), 1):
            f0, f1 = max(0, int(round(t0 * fps))), min(n_frames, int(round(t1 * fps)))
            pres = sum(presenter[f0:f1]) / max(f1 - f0, 1)
            shift = t0 - s["subtitle_start"]
            flags = []
            if not s["terminal_punctuation"]:
                flags.append("No sentence-final punctuation at story end")
            if t1 <= t0:
                flags.append("Non-positive aligned duration")
            if shift < -1.0:
                flags.append("Aligned start more than 1 s before speech")
            if shift > 10.0:
                flags.append("Aligned start more than 10 s after speech")
            if pres < 0.5:
                flags.append("Presenter on screen for under half of aligned span")
            if t0 < s["story_window"][0] - 0.01 or t1 > s["story_window"][1] + 1.01:
                flags.append("Aligned span outside story window")
            row = {
                "id": f"{vid}_s{i:03d}", "episode_id": vid, "date": ep_meta["date"], "split": split_of[vid],
                "number": i, **{k: s[k] for k in ["story_id", "story_number", "kind", "cue_ids", "text"]},
                "start": round(t0, 3), "end": round(t1, 3),
                "frame_start": f0, "frame_end": f1,
                "subtitle_start": s["subtitle_start"], "subtitle_end": s["subtitle_end"],
                "shift_from_speech_s": round(shift, 3), "presenter_fraction": round(pres, 3),
                "flags": flags, "story_flags": s["story_flags"], "fps": fps,
                "alignment": "SEA segment+align, no embeddings, RTMPose",
                "status": "automatic_unreviewed",
            }
            rows.append(row)
        (out_dir / "sentences.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        write_vtt(out_dir / "aligned.vtt", rows, "start", "end")
        shutil.copy(WORK / "subs_episode" / f"{vid}.vtt", out_dir / "sentences_audio_timed.vtt")
        # segmentation (SIGN, SENTENCE) + audio-timed and aligned sentence tiers, for ELAN
        e = pympi.Elan.Eaf(str(WORK / "seg" / SEG_SUB / f"{vid}.eaf"))
        for tier, k0, k1 in [("SENTENCE_AUDIO", "subtitle_start", "subtitle_end"), ("SENTENCE_ALIGNED", "start", "end")]:
            e.add_tier(tier)
            for r in rows:
                a0, a1 = int(r[k0] * 1000), int(r[k1] * 1000)
                e.add_annotation(tier, a0, max(a1, a0 + 1), r["text"])
        (out_dir / "segmentation.eaf").unlink(missing_ok=True)  # else pympi leaves a .bak copy
        e.to_file(str(out_dir / "segmentation.eaf"))
        all_samples += rows

    with open(out_root / "samples.jsonl", "w", encoding="utf-8") as fh:
        for r in all_samples:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    episodes_by_split = {s: [vid for vid in ids if split_of[vid] == s] for s in ("train", "val", "test")}
    out_splits = {
        "version": version,
        "method": splits["method"] + f" Episode split copied from {a.splits.parent.name}; "
                  f"{len(new)} other episodes added to {a.new_split}. Samples are sentence ids.",
        "episodes": episodes_by_split,
        "samples": {s: [r["id"] for r in all_samples if r["split"] == s] for s in ("train", "val", "test")},
    }
    (out_root / "splits.json").write_text(json.dumps(out_splits, indent=2, ensure_ascii=False), encoding="utf-8")

    durs = [r["end"] - r["start"] for r in all_samples]
    summary = {
        "release": version, "based_on": [str(p) for p in (a.episodes_dir or [V1 / "episodes"])],
        "episodes": len(ids), "episodes_added_to_" + a.new_split: len(new),
        "sentences": len(all_samples),
        "sentences_without_final_punctuation": sum(1 for r in all_samples if not r["text"].rstrip()[-1:] in ".?!\"'»”’)]"),
        "flagged_sentences": sum(1 for r in all_samples if r["flags"]),
        "aligned_hours": sum(durs) / 3600,
        "median_sentence_s": sorted(durs)[len(durs) // 2],
        "split_counts": {s: sum(1 for r in all_samples if r["split"] == s) for s in ["train", "val", "test"]},
        "split_episode_counts": {s: len(v) for s, v in episodes_by_split.items()},
        "poses": "frame_start/frame_end index each episode's own RTMPose chunks; put all episode "
                 "folders under one data root's episodes/ for training",
        "sea": {"repo": "https://github.com/J22Melody/SEA", "segmenter": "model_E4s-1.pth",
                "align_args": ALIGN_PARAMS, "post_subs_delta_bias_end": 1.0,
                "alignment_unit": "one SEA run per story, SIGN segments restricted to the story window",
                "pose": "RTMPose converted to MediaPipe Holistic layout, z=0, hand masked if mean score < 0.35, "
                        "non-presenter frames blanked (presenter gate)"},
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    checksums = {f.relative_to(out_root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in sorted(out_root.rglob("*")) if f.is_file() and f.name != "checksums.json"}
    (out_root / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()