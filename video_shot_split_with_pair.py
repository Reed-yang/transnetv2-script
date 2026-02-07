import argparse
import json
from pathlib import Path
from typing import List, Tuple

import av
import ffmpeg
import numpy as np
import torch
from transnetv2_pytorch import TransNetV2


def load_model(weights_path: Path) -> TransNetV2:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransNetV2()
    try:
        state_dict = torch.load(str(weights_path), map_location=device, weights_only=True)
    except TypeError:
        # Compatibility fallback for older torch versions without weights_only.
        state_dict = torch.load(str(weights_path), map_location=device)
    model.load_state_dict(state_dict)
    model.eval().to(device)
    return model


def load_video_frames(video_path: Path, output_size=(48, 27)) -> tuple[np.ndarray, float]:
    try:
        container = av.open(str(video_path))
    except av.AVError as exc:
        raise FileNotFoundError(f"Unable to open video: {video_path}") from exc

    frames: list[np.ndarray] = []
    output_w, output_h = output_size

    with container:
        video_stream = next((stream for stream in container.streams if stream.type == "video"), None)
        if video_stream is None:
            raise FileNotFoundError(f"No video stream found in: {video_path}")

        fps = float(video_stream.average_rate) if video_stream.average_rate else 30.0

        for frame in container.decode(video_stream):
            rgb_frame = frame.to_rgb()
            if rgb_frame.width != output_w or rgb_frame.height != output_h:
                rgb_frame = rgb_frame.reformat(width=output_w, height=output_h)
            frames.append(rgb_frame.to_ndarray())

    if not frames:
        raise ValueError(f"No frames extracted from {video_path}")

    stacked = np.stack(frames, axis=0).astype(np.uint8)
    return stacked, float(fps)


def predictions_to_scenes(predictions: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    labels = (predictions > threshold).astype(np.uint8)
    scenes = []
    t, t_prev, start = -1, 0, 0
    for i, t in enumerate(labels):
        if t_prev == 1 and t == 0:
            start = i
        if t_prev == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        t_prev = t
    if t == 0:
        scenes.append([start, i])
    if not scenes:
        return np.array([[0, len(labels)]], dtype=np.int32)
    return np.array(scenes, dtype=np.int32)


def get_len(split: tuple[int, int], fps: float) -> float:
    return (split[1] - split[0]) / fps


def combine_splits(first: tuple[int, int], second: tuple[int, int]) -> tuple[int, int]:
    return min(first[0], second[0]), max(first[1], second[1])


def extract_shots(predictions: np.ndarray, fps: float, min_shot_sec: float, threshold: float) -> list[tuple[int, int]]:
    scenes = predictions_to_scenes(predictions, threshold)
    splits: list[list[int]] = []
    for scene in scenes:
        start = int(scene[0])
        end = int(scene[1]) + 1  # make end exclusive
        if not splits:
            splits.append([start, end])
            continue
        if get_len(tuple(splits[-1]), fps) < min_shot_sec or get_len((start, end), fps) < min_shot_sec:
            merged_start, merged_end = combine_splits(tuple(splits[-1]), (start, end))
            splits[-1][0], splits[-1][1] = merged_start, merged_end
        else:
            splits.append([start, end])
    if not splits:
        return [(0, len(predictions))]

    shots: list[tuple[int, int]] = []
    for start, end in splits:
        start = max(0, start)
        end = max(start + 1, end)
        shots.append((start, end))

    for idx in range(len(shots) - 1):
        start, end = shots[idx]
        next_start = shots[idx + 1][0]
        adjusted_end = max(start + 1, min(end, next_start))
        shots[idx] = (start, adjusted_end)

    return shots


def save_shots(video_path: Path, shots: list[tuple[int, int]], fps: float, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = 0.0
    try:
        probe = ffmpeg.probe(str(video_path))
        has_audio = any(stream.get("codec_type") == "audio" for stream in probe.get("streams", []))
        duration = float(probe.get("format", {}).get("duration") or 0.0)
    except ffmpeg.Error:
        has_audio = False
        duration = 0.0

    frame_duration = 1.0 / fps if fps > 0 else 0.0

    for idx, (start, end) in enumerate(shots):
        if end <= start:
            continue
        output_file = output_dir / f"shot_{idx:03d}.mp4"
        start_time = start / fps
        end_time = end / fps

        if duration > 0.0 and end_time > duration:
            end_time = duration
        if end_time <= start_time and frame_duration > 0.0:
            end_time = start_time + frame_duration

        def attempt_codec(codec_name: str) -> tuple[bool, str]:
            input_stream = ffmpeg.input(str(video_path))
            video_trim = input_stream.video.trim(start_frame=start, end_frame=end).setpts("PTS-STARTPTS")
            audio_trim = None
            if has_audio:
                audio_trim = (
                    input_stream.audio.filter_("atrim", start=start_time, end=end_time).filter_("asetpts", "PTS-STARTPTS")
                )

            output_kwargs: dict[str, str | int] = {"movflags": "+faststart"}
            if codec_name == "libx264":
                output_kwargs.update({"vcodec": "libx264", "preset": "veryfast", "crf": 18})
            elif codec_name == "libopenh264":
                output_kwargs.update({"vcodec": "libopenh264", "b:v": "4M", "pix_fmt": "yuv420p"})
            else:
                raise ValueError(f"Unsupported codec: {codec_name}")

            try:
                if audio_trim is not None:
                    stream = ffmpeg.output(
                        video_trim,
                        audio_trim,
                        str(output_file),
                        acodec="aac",
                        audio_bitrate="128k",
                        **output_kwargs,
                    )
                else:
                    stream = ffmpeg.output(video_trim, str(output_file), **output_kwargs)
                stream = stream.overwrite_output()
                stream.run(capture_stdout=True, capture_stderr=True)
                return True, ""
            except ffmpeg.Error as exc:
                stderr_output = exc.stderr
                if isinstance(stderr_output, bytes):
                    stderr_output = stderr_output.decode("utf-8", errors="ignore")
                return False, str(stderr_output)

        codecs_to_try = ["libx264", "libopenh264"]
        last_error = ""
        for codec_name in codecs_to_try:
            ok, err = attempt_codec(codec_name)
            if ok:
                break
            last_error = err
        else:
            raise RuntimeError(f"Failed to save shot {idx} to {output_file}\nffmpeg stderr: {last_error}")


def get_video_metadata(video_path: Path) -> tuple[float, int]:
    try:
        container = av.open(str(video_path))
    except av.AVError as exc:
        raise FileNotFoundError(f"Unable to open video: {video_path}") from exc

    with container:
        video_stream = next((stream for stream in container.streams if stream.type == "video"), None)
        if video_stream is None:
            raise FileNotFoundError(f"No video stream found in: {video_path}")

        fps = float(video_stream.average_rate) if video_stream.average_rate else 0.0
        frame_count = int(video_stream.frames or 0)

        if frame_count <= 0:
            frame_count = sum(1 for _ in container.decode(video_stream))

        if fps <= 0.0:
            duration_seconds = None
            if video_stream.duration is not None and video_stream.time_base is not None:
                duration_seconds = float(video_stream.duration * video_stream.time_base)
            elif container.duration is not None:
                duration_seconds = float(container.duration) / float(av.time_base)

            if duration_seconds and duration_seconds > 0 and frame_count > 0:
                fps = frame_count / duration_seconds

        if fps <= 0.0:
            raise RuntimeError(f"Unable to determine FPS for video: {video_path}")
        if frame_count <= 0:
            raise RuntimeError(f"Unable to determine frame count for video: {video_path}")

        return float(fps), int(frame_count)


def remap_shots_to_fps(
    shots: List[Tuple[int, int]],
    src_fps: float,
    dst_fps: float,
    max_frames: int,
) -> List[Tuple[int, int]]:
    if not shots:
        return []
    if src_fps <= 0 or dst_fps <= 0:
        raise ValueError("Source and destination FPS must be positive.")

    factor = dst_fps / src_fps
    remapped: List[Tuple[int, int]] = []
    for start, end in shots:
        start_mapped = int(round(start * factor))
        end_mapped = int(round(end * factor))
        if max_frames > 0:
            start_mapped = max(0, min(start_mapped, max_frames - 1))
            end_mapped = max(0, min(end_mapped, max_frames))
        if end_mapped <= start_mapped:
            end_mapped = start_mapped + 1 if max_frames == 0 else min(max_frames, start_mapped + 1)
        remapped.append((start_mapped, end_mapped))

    for idx in range(len(remapped) - 1):
        start, end = remapped[idx]
        next_start = remapped[idx + 1][0]
        adjusted_end = max(start + 1, min(end, next_start))
        remapped[idx] = (start, adjusted_end)

    if remapped:
        last_start, last_end = remapped[-1]
        if max_frames > 0:
            last_end = min(max_frames, max(last_start + 1, last_end))
        remapped[-1] = (last_start, last_end)

    return remapped


def save_shots_metadata(file_path: Path, shots: list[tuple[int, int]], fps: float, frame_count: int) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    serializable_shots = [[int(start), int(end)] for start, end in shots]
    payload = {"fps": float(fps), "frame_count": int(frame_count), "shots": serializable_shots}
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_shots_metadata(file_path: Path) -> tuple[list[tuple[int, int]], float, int]:
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except UnicodeDecodeError as exc:
        raise ValueError(f"Shot metadata file must be UTF-8 text: {file_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Shot metadata file contains invalid JSON: {file_path}") from exc
    shots_raw = data.get("shots")
    if not isinstance(shots_raw, list) or not shots_raw:
        raise ValueError(f"No shot data found in {file_path}")
    shots: list[tuple[int, int]] = []
    for pair in shots_raw:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid shot pair {pair} in {file_path}")
        start, end = int(pair[0]), int(pair[1])
        if end <= start:
            end = start + 1
        shots.append((start, end))
    fps = float(data.get("fps", 0.0))
    if fps <= 0.0:
        raise ValueError(f"Invalid fps stored in {file_path}")
    frame_count = int(data.get("frame_count", 0))
    if frame_count <= 0:
        raise ValueError(f"Invalid frame count stored in {file_path}")
    return shots, fps, frame_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run shot detection on a source video and apply the same splits to additional aligned videos."
    )
    parser.add_argument("--source-video", type=Path, default=Path("assets/shorts_1min.mp4"))
    parser.add_argument(
        "--paired-video",
        action="append",
        default=[],
        help="Additional video aligned with the source. "
        "Use repeatedly for multiple inputs, optionally prefix with name=path to override the output folder name.",
    )
    parser.add_argument("--weights", type=Path, default=Path("transnetv2-pytorch-weights.pth"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_shots"))
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--min-shot-sec", type=float, default=0.3)
    parser.add_argument(
        "--save-shots-file",
        type=Path,
        default=None,
        help="Optional path to export shot metadata as JSON text.",
    )
    parser.add_argument(
        "--load-shots-file",
        type=Path,
        default=None,
        help="Path to an existing shot metadata JSON file. When set, source video is not required.",
    )
    args = parser.parse_args()

    if args.load_shots_file and not args.load_shots_file.exists():
        raise FileNotFoundError(f"Shot metadata file not found: {args.load_shots_file}")
    if args.load_shots_file and args.load_shots_file.is_dir():
        raise ValueError("--load-shots-file must point to a file, not a directory.")

    using_saved_shots = args.load_shots_file is not None
    shots: list[tuple[int, int]]
    src_fps: float
    src_frame_count: int

    if using_saved_shots:
        shots, src_fps, src_frame_count = load_shots_metadata(args.load_shots_file)
    else:
        if not args.source_video.exists():
            raise FileNotFoundError(f"Source video not found: {args.source_video}")
        if not args.weights.exists():
            raise FileNotFoundError(f"Weights file not found: {args.weights}")
        model = load_model(args.weights)
        device = next(model.parameters()).device
        frames, src_fps = load_video_frames(args.source_video)
        src_frame_count = frames.shape[0]
        video_tensor = torch.from_numpy(frames).unsqueeze(0).to(device)

        with torch.no_grad():
            single_frame_pred, _ = model(video_tensor)

        predictions = torch.sigmoid(single_frame_pred).squeeze(0).squeeze(-1).cpu().numpy()
        shots = extract_shots(predictions, fps=src_fps, min_shot_sec=args.min_shot_sec, threshold=args.threshold)

    def register_name(base_name: str, used: set[str]) -> str:
        base = base_name or "video"
        if base not in used:
            used.add(base)
            return base
        idx = 1
        while True:
            candidate = f"{base}_{idx:02d}"
            if candidate not in used:
                used.add(candidate)
                return candidate
            idx += 1

    used_folders: set[str] = set()
    if not using_saved_shots:
        source_output_name = register_name(args.source_video.stem or "source", used_folders)
        source_output_dir = args.output_dir / source_output_name
        default_shots_file = source_output_dir / "shots.json"
        save_shots_metadata(args.save_shots_file or default_shots_file, shots, src_fps, src_frame_count)
        if args.save_shots_file and args.save_shots_file != default_shots_file:
            save_shots_metadata(default_shots_file, shots, src_fps, src_frame_count)
        save_shots(args.source_video, shots, fps=src_fps, output_dir=source_output_dir)
    elif args.save_shots_file:
        save_shots_metadata(args.save_shots_file, shots, src_fps, src_frame_count)

    paired_videos: list[tuple[Path, str]] = []
    for entry in args.paired_video:
        if "=" in entry:
            name_part, path_part = entry.split("=", 1)
            name = name_part.strip()
            path_str = path_part.strip()
        else:
            name = ""
            path_str = entry.strip()
        if not path_str:
            raise ValueError("Paired video entry must include a path.")
        video_path = Path(path_str)
        if not video_path.exists():
            raise FileNotFoundError(f"Paired video not found: {video_path}")
        output_name = register_name(name or video_path.stem, used_folders)
        paired_videos.append((video_path, output_name))

    for video_path, output_name in paired_videos:
        fps, total_frames = get_video_metadata(video_path)
        remapped_shots = remap_shots_to_fps(shots, src_fps=src_fps, dst_fps=fps, max_frames=total_frames)
        save_shots(video_path, remapped_shots, fps=fps, output_dir=args.output_dir / output_name)


if __name__ == "__main__":
    main()
