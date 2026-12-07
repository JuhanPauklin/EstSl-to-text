# Sentence-level ERR pairs with SEA

ERR v1 pairs each whole news story with its text: a median of 43 s and 3 sentences per sample. To get shorter sentence-level pairs, we ran [SEA](https://github.com/J22Melody/SEA) (Segment, Embed, Align). It first finds sign boundaries in the poses, then moves each subtitle onto the run of signs that best fits it. We used the **segment + align** variant without embeddings: SignCLIP has not been trained for EstSL, so it would add little.

SEA expects MediaPipe Holistic poses, but ERR was extracted with RTMPose (COCO-WholeBody, 2D). `scripts/rtmpose_to_holistic_pose.py` converts it, so we did not have to run pose extraction again.

The output is **err_estsl_v2**: 1806 sentence pairs from the same 73 episodes and the same episode split as v1. The data is not in this repo.

## Results

### 1. Does converted RTMPose segment like MediaPipe? (pilot, one episode)

Episode `1610194073` (7.5 min, 11,200 frames, 84 subtitle cues). We ran MediaPipe Holistic on the video with the same crop as RTMPose, then segmented and aligned three pose sources with SEA's BOBSL settings:

- `mediapipe`: real MediaPipe Holistic (the reference)
- `mediapipe_noz`: the same, with depth (z) set to 0. RTMPose has no depth, so this separates "no depth" from "different detector"
- `rtmpose`: converted RTMPose

Keypoints (`results/pose_diff.json`): after conversion, RTMPose body and hand points lie within about 0.03–0.04 shoulder widths of MediaPipe's (median), and 0.05–0.13 at p90. Both detectors agree on whether a hand is present in about 95% of frames.

Segmentation and alignment against MediaPipe (`results/compare.json`):

| | mediapipe_noz | rtmpose |
|---|---|---|
| Sign/non-sign frame agreement | 99.2% | 82.3% |
| Signing-frame IoU | 0.98 | 0.72 |
| Sign boundary F1 @ 3 frames | 0.99 | 0.79 |
| Sign segment F1 @ IoU 0.5 | 0.99 | 0.63 |
| Aligned cue start, median abs. diff | 0.00 s | 0.08 s |
| Aligned cue starts within 0.5 s / 1 s | 96% / 99% | 81% / 93% |
| Aligned cue ends within 0.5 s / 1 s | 96% / 99% | 79% / 93% |

Dropping depth changes almost nothing. Switching detector changes individual sign boundaries noticeably, but the final subtitle alignment mostly agrees: median difference 0.08 s, 93% of cues within 1 s. That is well inside SEA's own error on BOBSL (median absolute start offset 0.54 s against ground truth), so we used RTMPose for everything.

### 2. err_estsl_v2 (all 73 episodes)

Full numbers and exact settings: `results/err_estsl_v2_summary.json`.

| | |
|---|---|
| Episodes | 73 (same as v1) |
| Sentence pairs | 1806 (train 1254 / val 272 / test 280) |
| Aligned signing | 5.2 h |
| Median sentence length | 9.2 s |
| Median shift from speech timing | +1.9 s (signing lags speech) |
| Sentences with at least one flag | 115 (6%) |

Flags: aligned start more than 1 s before speech (83), presenter on screen for less than half the span (21, usually speech over a cutaway), span outside the story window (17), no final punctuation at story end (12).

What we changed from a plain SEA run:

- **Sentences, not cues.** ERR's automatic subtitle cues often split a sentence. Cues are merged within a story until the text ends with `.`, `?` or `!`. ERR's "automatic subtitles" disclaimer cues are dropped.
- **One alignment run per story.** Each run uses only the SIGN segments inside that story's v1 window. Aligning whole episodes pulled 57% of story-opening sentences back into the previous story's signing.
- **Presenter gate.** Frames where the tracked person is not the studio presenter (intro graphics, cutaways, the closing wide shot) are blanked before segmentation.
- Hands with mean RTMPose score < 0.35 are masked, to match MediaPipe dropping a hand it cannot find.

**Caveat:** there is no hand-checked timing for ERR, so we have not measured v2's alignment accuracy. Everything is `automatic_unreviewed`. Consecutive sentences usually overlap by about 1 s because of SEA's +1 s end bias.

## How to use

Everything here runs in its own venv in `sea/`, separate from the main project, because SEA's segmenter pins different packages. Tested on Windows with Python 3.12. The paths in the scripts assume a Windows venv (`.venv/Scripts/`).

### Setup

From the repo root:

```bash
cd sea
git clone https://github.com/J22Melody/SEA       # ignored by git
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

The segmenter model `model_E4s-1.pth` ships inside the segmentation package; nothing else needs downloading.

### Build sentence pairs (err_estsl_v2)

Extract `err_estsl_v1` into `data/` as described in the main README, then from the repo root:

```bash
sea\.venv\Scripts\python sea\scripts\build_sentences.py
```

This reads `data/err_estsl_v1/episodes/`, writes intermediate files to `sea/v2_work/` and the release to `data/err_estsl_v2/`. Converted poses and segmentations are cached in `v2_work/`, so a rerun only redoes merging and alignment. `--only ID ...` limits the build to some episodes.

To add newly extracted episodes, pass every folder that holds episodes. Episodes in v1's `splits.json` keep their split; new ones go to `--new-split` (default `train`), so val and test stay fixed:

```bash
sea\.venv\Scripts\python sea\scripts\build_sentences.py ^
    --episodes-dir data\err_estsl_v1\episodes ^
    --episodes-dir C:\path\to\new\episodes --out data\err_estsl_v3
```

An episode folder is used only if it has `complete.json`, `stories.json`, `config.json` and `chunks/*.npz`, as the ERR extractor writes them.

Release contents (per sentence in `samples.jsonl` and `episodes/<id>/sentences.json`): `text`, `start`/`end` and `frame_start`/`frame_end` (the aligned span), `subtitle_start`/`subtitle_end` (speech timing), `flags`, `split`. No poses are copied: slice the v1 chunks with `frame_start:frame_end`. `episodes/<id>/segmentation.eaf` opens in [ELAN](https://archive.mpi.nl/tla/elan) with the sign segments and both sentence timings as tiers, which is the easiest way to spot-check against the video.

### Rerun the pilot comparison

This needs the episode video at `sea/video/1610194073.mp4` (not shared), its v1 `subtitles.vtt` copied to `sea/subs/1610194073.vtt`, and `1610194073` as the only line of `sea/ids.txt`. Run in Git Bash from `sea/`:

```bash
mkdir -p poses/mediapipe poses/rtmpose
.venv/Scripts/python -I scripts/run_holistic.py video/1610194073.mp4 poses/mediapipe/1610194073.pose --crop 0 0 1050 1080
.venv/Scripts/python -I scripts/rtmpose_to_holistic_pose.py ../data/err_estsl_v1/episodes/1610194073 poses/rtmpose/1610194073.pose
.venv/Scripts/python scripts/pose_diff.py          # results/pose_diff.json, also writes poses/mediapipe_noz
for n in mediapipe mediapipe_noz rtmpose; do bash scripts/segment_and_align.sh $n; done
.venv/Scripts/python scripts/compare.py mediapipe mediapipe_noz rtmpose   # results/compare.json
```

`-I` keeps a user-site TensorFlow from being imported by mediapipe. pose-format 0.15.0's `videos_to_poses` command is broken, which is why `run_holistic.py` exists.

## Files

| | |
|---|---|
| `scripts/rtmpose_to_holistic_pose.py` | RTMPose episode → MediaPipe-layout `.pose`; optional presenter gate |
| `scripts/build_sentences.py` | Full pipeline: convert, segment, merge sentences, align per story, write release |
| `scripts/run_holistic.py` | MediaPipe Holistic on a (cropped) video, for the pilot |
| `scripts/pose_diff.py` | Keypoint differences MediaPipe vs RTMPose; makes the z=0 copy |
| `scripts/segment_and_align.sh` | SEA segment + align for one pilot pose source |
| `scripts/compare.py` | Segmentation/alignment agreement between pose sources |
| `results/` | Pilot metrics and the v2 build summary |
