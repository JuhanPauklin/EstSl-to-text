#!/usr/bin/env bash
# usage: scripts/segment_and_align.sh <pose_source_name>   (reads poses/<name>/1610194073.pose)
# Runs SEA step 1 (segment, E4s-1, b=30 o=50) and step 3.a (align without embeddings) with the
# README's BOBSL settings.
set -euo pipefail
cd "$(dirname "$0")/.."
N="$1"; VID=1610194073; PY=.venv/Scripts/python
mkdir -p "seg/$N/E4s-1_30_50"
.venv/Scripts/pose_to_segments --no-pose-link --model=model_E4s-1.pth \
  --pose="poses/$N/$VID.pose" --elan="seg/$N/E4s-1_30_50/$VID.eaf" \
  --sign-b-threshold 30 --sign-o-threshold 50 --subtitles="subs/$VID.vtt" > "logs_seg_$N.txt" 2>&1
cd SEA
../$PY align.py --overwrite --mode=inference --video_ids ../ids.txt --num_workers=1 \
  --dp_duration_penalty_weight 1 --dp_gap_penalty_weight 5 --dp_max_gap 10 --dp_window_size 50 \
  --sign-b-threshold 30 --sign-o-threshold 50 --pr_subs_delta_bias_start 2.6 --pr_subs_delta_bias_end 2.1 \
  --similarity_measure none --segmentation_dir "../seg/$N" --pr_sub_path ../subs \
  --gt_sub_path ../subs_gt_none --save_dir "../aligned/$N" > "../logs_align_$N.txt" 2>&1
echo "done $N"
