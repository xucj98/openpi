"""Build and audit the raw-episode to LeRobot episode manifest."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import cv2
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
import tyro

from openpi.demospeedup import MANIFEST_SCHEMA_VERSION

VIDEO_FILES = ("leftImg.mp4", "faceImg.mp4", "rightImg.mp4")


@dataclasses.dataclass(frozen=True)
class Args:
    raw_root: str
    repo_id: str
    output_root: str
    expected_episodes: int


def _read_raw_metadata(episode_dir: Path) -> tuple[int, float]:
    json_path = episode_dir / f"{episode_dir.name}.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing raw episode JSON: {json_path}")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    total = int(payload.get("total", len(payload.get("data", []))))
    data_length = len(payload.get("data", []))
    if total != data_length:
        raise ValueError(f"Raw JSON length mismatch in {json_path}: total={total}, data={data_length}")
    fps = float(payload.get("fps", 0.0))
    if total < 2 or fps <= 0:
        raise ValueError(f"Invalid raw episode metadata in {json_path}: total={total}, fps={fps}")
    return total, fps


def _video_frame_count(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw video: {path}")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open raw video: {path}")
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()


def build_manifest(args: Args) -> dict:
    raw_root = Path(args.raw_root).resolve()
    raw_episodes = sorted(
        path for path in raw_root.iterdir() if path.is_dir() and (path / f"{path.name}.json").is_file()
    )
    if len(raw_episodes) != args.expected_episodes:
        raise ValueError(f"Expected {args.expected_episodes} raw episodes, found {len(raw_episodes)}")

    metadata = LeRobotDatasetMetadata(args.repo_id)
    if metadata.total_episodes != args.expected_episodes:
        raise ValueError(f"Expected {args.expected_episodes} LeRobot episodes, found {metadata.total_episodes}")
    if len(metadata.episodes) != len(raw_episodes):
        raise ValueError(
            f"Raw/LeRobot episode count mismatch: raw={len(raw_episodes)}, lerobot={len(metadata.episodes)}"
        )

    entries = []
    for episode_index, episode_dir in enumerate(raw_episodes):
        raw_count, raw_fps = _read_raw_metadata(episode_dir)
        video_counts = {name: _video_frame_count(episode_dir / name) for name in VIDEO_FILES}
        synchronized_count = min(raw_count, *video_counts.values())
        lerobot_count = int(metadata.episodes[episode_index]["length"])
        # The converter stores state[i] and action[i+1], hence one fewer frame.
        expected_lerobot_count = synchronized_count - 1
        if lerobot_count != expected_lerobot_count:
            raise ValueError(
                f"Episode {episode_index} ({episode_dir.name}) length mismatch: "
                f"raw={raw_count}, videos={video_counts}, synchronized={synchronized_count}, "
                f"expected_lerobot={expected_lerobot_count}, actual_lerobot={lerobot_count}"
            )
        if abs(raw_fps - float(metadata.fps)) > 1e-6:
            raise ValueError(f"Episode {episode_index} fps mismatch: raw={raw_fps}, lerobot={metadata.fps}")
        entries.append(
            {
                "episode_index": episode_index,
                "raw_episode_name": episode_dir.name,
                "raw_episode_path": str(episode_dir),
                "raw_frame_count": raw_count,
                "video_frame_counts": video_counts,
                "synchronized_frame_count": synchronized_count,
                "lerobot_frame_count": lerobot_count,
                "fps": raw_fps,
                "label_file": f"episodes/episode_{episode_index:06d}.json",
                "chunks_file": f"chunks/episode_{episode_index:06d}.npz",
                "plot_file": f"visualizations/episode_{episode_index:06d}.png",
                "video_file": f"visualizations/episode_{episode_index:06d}.mp4",
            }
        )

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "repo_id": args.repo_id,
        "raw_root": str(raw_root),
        "ordering": "lexicographically sorted raw episode directories; identical to converter find_episodes()",
        "fps": float(metadata.fps),
        "episode_count": len(entries),
        "episodes": entries,
    }


def main(args: Args) -> None:
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args)
    path = output_root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audited {manifest['episode_count']} episodes; wrote {path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
