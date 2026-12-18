"""Frame extraction utilities for video deepfake detection (10 uniform RGB 128x128 frames)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

VALID_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
DEFAULT_FRAME_COUNT = 10
DEFAULT_FRAME_SIZE = (128, 128)


def extract_uniform_frames(
    video_path: Path,
    frame_count: int = DEFAULT_FRAME_COUNT,
    output_size: Tuple[int, int] = DEFAULT_FRAME_SIZE,
) -> Optional[np.ndarray]:
    """Extract `frame_count` uniformly spaced RGB frames resized to `output_size`.

    Returns uint8 array of shape (frame_count, height, width, 3) in RGB order,
    or None if the video cannot be opened or contains zero readable frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if total_frames > 0:
        indices = np.linspace(0, max(total_frames - 1, 0), num=frame_count, dtype=int)
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, output_size, interpolation=cv2.INTER_AREA)
            frames.append(resized)
    else:
        # Fallback sequential read when container metadata omits frame count
        raw_frames = []
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw_frames.append(cv2.resize(rgb, output_size, interpolation=cv2.INTER_AREA))
        if raw_frames:
            indices = np.linspace(0, len(raw_frames) - 1, num=frame_count, dtype=int)
            frames = [raw_frames[int(i)] for i in indices]

    cap.release()

    if not frames:
        return None

    # Pad short clips by repeating the last valid frame instead of silently dropping valid clips
    while len(frames) < frame_count:
        frames.append(frames[-1].copy())

    return np.asarray(frames[:frame_count], dtype=np.uint8)


def extract_and_cache_video(
    video_path: Path,
    cache_path: Path,
    frame_count: int = DEFAULT_FRAME_COUNT,
    output_size: Tuple[int, int] = DEFAULT_FRAME_SIZE,
    overwrite: bool = False,
) -> bool:
    """Extract frames from a video and save as a uint8 .npy file."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not overwrite:
        return True

    frames = extract_uniform_frames(video_path, frame_count=frame_count, output_size=output_size)
    if frames is None or frames.shape != (frame_count, output_size[1], output_size[0], 3):
        return False

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, frames)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 10 uniform RGB frames from a video or folder.")
    parser.add_argument("--input", type=Path, required=True, help="Input video file or directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write .npy frame tensors.")
    parser.add_argument("--frame-count", type=int, default=DEFAULT_FRAME_COUNT)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_size = (args.size, args.size)
    if args.input.is_file():
        out_path = args.output_dir / f"{args.input.stem}.npy"
        ok = extract_and_cache_video(args.input, out_path, args.frame_count, output_size, args.overwrite)
        print(f"{'Extracted' if ok else 'Failed'}: {args.input} -> {out_path}")
        return

    videos = [p for p in sorted(args.input.rglob("*")) if p.is_file() and p.suffix.lower() in VALID_VIDEO_EXTENSIONS]
    succeeded = 0
    for video_path in videos:
        rel = video_path.relative_to(args.input).with_suffix(".npy")
        if extract_and_cache_video(video_path, args.output_dir / rel, args.frame_count, output_size, args.overwrite):
            succeeded += 1
    print(f"Extracted {succeeded}/{len(videos)} videos into {args.output_dir}")


if __name__ == "__main__":
    main()
