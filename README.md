# Easy Scene Split via TransNetv2

Use `uv` to manage dependencies and run the TransNetV2 video shot-splitting script with one command.

## What is in this repo

- `video_shot_split_with_pair.py`
  - Main entry script.
  - Features:
    - Performs TransNetV2 shot splitting on the source video.
    - Exports each shot as a separate mp4.
    - Saves/loads `shots.json` metadata.
    - Remaps the source's split results to multiple `paired video`s (by FPS/frame count).
- `transnetv2_pytorch.py`
  - PyTorch model definition for TransNetV2.
- `transnetv2-pytorch-weights.pth`
  - Pre-trained weights.
- `assets/shorts_1min.mp4`
  - Sample video.

## Prerequisites

- `uv` installed (https://docs.astral.sh/uv/)
- System has `ffmpeg` / `ffprobe` available

## Setup (uv)

```bash
uv sync
```

Creates `.venv` and installs dependencies (`torch`, `av`, `numpy`, `ffmpeg-python`).

## Quick Start

对 `assets` 示例视频做 scene split：

```bash
uv run python video_shot_split_with_pair.py \
  --source-video assets/shorts_1min.mp4 \
  --output-dir output_shots_uv
```

Or use the one-click script `split-demo.sh`:

```bash
./split-demo.sh
```

With custom arguments (passed through to the main script):

```bash
./split-demo.sh --threshold 0.35 --min-shot-sec 0.4
```

Default output:

- When using `uv run python ... --output-dir output_shots_uv`: `output_shots_uv/shorts_1min/*`
- When using `./split-demo.sh`: `output_shots_demo/shorts_1min/*`

## Usage

View arguments:

```bash
uv run python video_shot_split_with_pair.py --help
```

Common arguments:

- `--source-video`: Source video (default `assets/shorts_1min.mp4`)
- `--weights`: Weights file (default `transnetv2-pytorch-weights.pth`)
- `--output-dir`: Output directory (default `output_shots`)
- `--threshold`: Split threshold (default `0.3`)
- `--min-shot-sec`: Minimum shot duration (default `0.3` seconds)
- `--save-shots-file`: Explicitly save split metadata JSON
- `--load-shots-file`: Load existing metadata JSON directly (skip source inference)
- `--paired-video`: Paired video(s); can be passed multiple times. Format:
  - `--paired-video /path/to/aligned.mp4`
  - `--paired-video name=/path/to/aligned.mp4`

### Apply source splits to paired videos

```bash
uv run python video_shot_split_with_pair.py \
  --source-video assets/shorts_1min.mp4 \
  --paired-video cam_b=assets/shorts_1min.mp4 \
  --paired-video cam_c=assets/shorts_1min.mp4 \
  --output-dir output_shots_multi
```

### Reuse saved shots metadata

```bash
uv run python video_shot_split_with_pair.py \
  --load-shots-file output_shots_uv/shorts_1min/shots.json \
  --paired-video paired=assets/shorts_1min.mp4 \
  --output-dir output_shots_uv_load
```

## Validation status in this workspace

Verified in this workspace:

1. `uv sync` succeeds.
2. `uv run` successfully splits `assets/shorts_1min.mp4`.
3. Produces `28` shot files and `shots.json`.
4. `--load-shots-file` + `--paired-video` path runs correctly.

## Notes

- The script automatically prefers CUDA when available, otherwise uses CPU.
- When exporting segments, if `libx264` is unavailable, it will automatically try `libopenh264`.
