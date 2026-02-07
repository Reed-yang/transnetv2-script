#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

SOURCE_VIDEO="${SOURCE_VIDEO:-assets/shorts_1min.mp4}"
OUTPUT_DIR="${OUTPUT_DIR:-output_shots_demo}"

uv run python video_shot_split_with_pair.py \
  --source-video "$SOURCE_VIDEO" \
  --output-dir "$OUTPUT_DIR" \
  "$@"
