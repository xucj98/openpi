"""Resumable strict DemoSpeedup entropy labelling for a PI0.5 checkpoint."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import cv2
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import tyro

import openpi.demospeedup as demospeedup
from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.training import checkpoint_metadata
from openpi.training import data_loader


@dataclasses.dataclass(frozen=True)
class Args:
    checkpoint: str
    label_root: str
    episodes: str | None = None
    num_episodes: int | None = None
    num_noises: int = 10
    num_steps: int = 10
    bandwidth: float = 1.0
    action_start: int = 14
    action_end: int = 28
    seed: int = 42
    frame_batch_size: int = 4
    # Sample only this many frames, verify stochastic chunks, and exit without writing labels.
    smoke_frames: int | None = None
    overwrite: bool = False
    write_video: bool = True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _parse_episode_selection(value: str | None, total: int) -> list[int]:
    if value is None:
        return list(range(total))
    selected: set[int] = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            selected.update(range(int(start_text), int(end_text) + 1))
        else:
            selected.add(int(part))
    result = sorted(selected)
    if not result or result[0] < 0 or result[-1] >= total:
        raise ValueError(f"Invalid episode selection {value!r} for {total} episodes")
    return result


def _sample_normalized_chunks(
    policy: Any, samples: list[dict[str, Any]], args: Args, key: jax.Array
) -> np.ndarray:
    if policy._is_pytorch_model:  # noqa: SLF001
        raise NotImplementedError("Strict multi-noise entropy labelling currently requires a JAX checkpoint")
    transformed = [
        policy._input_transform(jax.tree.map(lambda value: value, sample))  # noqa: SLF001
        for sample in samples
    ]
    stacked = jax.tree.map(
        lambda *values: jnp.stack([jnp.asarray(np.asarray(value)) for value in values], axis=0), *transformed
    )
    repeated = jax.tree.map(lambda value: jnp.repeat(value, args.num_noises, axis=0), stacked)
    observation = _model.Observation.from_dict(repeated)
    noise_key, sample_key = jax.random.split(key)
    noise = jax.random.normal(
        noise_key,
        (len(samples) * args.num_noises, policy._model.action_horizon, policy._model.action_dim),  # noqa: SLF001
    )
    actions = policy._sample_actions(  # noqa: SLF001
        sample_key,
        observation,
        num_steps=args.num_steps,
        noise=noise,
    )
    return np.asarray(actions, dtype=np.float32).reshape(
        len(samples), args.num_noises, policy._model.action_horizon, policy._model.action_dim  # noqa: SLF001
    )


def _plot_episode(path: Path, entropy: np.ndarray, result: dict[str, np.ndarray], fps: float) -> None:
    time_axis = np.arange(entropy.size) / fps
    labels = result["labels"]
    figure, axis = plt.subplots(figsize=(16, 4.5))
    start = 0
    while start < labels.size:
        stop = start + 1
        while stop < labels.size and labels[stop] == labels[start]:
            stop += 1
        color = "#d8f3dc" if labels[start] == demospeedup.PRECISION_LABEL else "#ffe5d9"
        axis.axvspan(time_axis[start], time_axis[min(stop - 1, labels.size - 1)], color=color, alpha=0.7)
        start = stop
    axis.plot(time_axis, result["entropy_normalized"], linewidth=1.0, label="normalized entropy")
    axis.scatter(
        time_axis[result["outlier_mask"]], result["entropy_normalized"][result["outlier_mask"]], s=8, label="IF outlier"
    )
    axis.axhline(0.0, color="black", linewidth=0.6)
    axis.set_xlabel("time (s)")
    axis.set_ylabel("episode-normalized entropy")
    axis.legend(loc="upper right")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _write_overlay_video(
    output_path: Path,
    raw_episode_path: Path,
    entropy_normalized: np.ndarray,
    labels: np.ndarray,
    fps: float,
) -> None:
    captures = [
        cv2.VideoCapture(str(raw_episode_path / name)) for name in ("leftImg.mp4", "faceImg.mp4", "rightImg.mp4")
    ]
    try:
        widths = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) for capture in captures]
        heights = [int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) for capture in captures]
        target_height = min(heights)
        resized_widths = [round(width * target_height / height) for width, height in zip(widths, heights, strict=True)]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (sum(resized_widths), target_height),
        )
        if not writer.isOpened():
            raise ValueError(f"Cannot create visualization video {output_path}")
        for frame_index in range(labels.size):
            frames = []
            for capture, width in zip(captures, resized_widths, strict=True):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Video ended before label frame {frame_index} in {raw_episode_path}")
                frames.append(cv2.resize(frame, (width, target_height)))
            canvas = np.concatenate(frames, axis=1)
            precision = labels[frame_index] == demospeedup.PRECISION_LABEL
            text = f"frame={frame_index} entropy_z={entropy_normalized[frame_index]:+.3f} {'PRECISION r2' if precision else 'CASUAL r4'}"
            color = (80, 220, 80) if precision else (80, 160, 255)
            cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 720), 42), (0, 0, 0), -1)
            cv2.putText(canvas, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
            writer.write(canvas)
        writer.release()
    finally:
        for capture in captures:
            capture.release()


def main(args: Args) -> None:
    if args.num_noises < 2:
        raise ValueError("num_noises must be at least 2")
    if args.frame_batch_size < 1:
        raise ValueError("frame_batch_size must be positive")
    manifest = demospeedup.load_manifest(args.label_root)
    checkpoint = Path(args.checkpoint).resolve()
    config = checkpoint_metadata.load_train_config(checkpoint)
    if config.model.action_horizon != 20:
        raise ValueError(f"Proxy action_horizon must be 20, got {config.model.action_horizon}")
    if not (0 <= args.action_start < args.action_end <= config.model.action_dim):
        raise ValueError(f"Invalid action slice {args.action_start}:{args.action_end}")
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.repo_id != manifest["repo_id"]:
        raise ValueError(f"Checkpoint repo_id {data_config.repo_id!r} does not match manifest {manifest['repo_id']!r}")

    dataset = data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    policy = policy_config.create_trained_policy(
        config,
        checkpoint,
        repack_transforms=data_config.repack_transforms,
        sample_kwargs={"num_steps": args.num_steps},
    )
    metadata_path = checkpoint / "metadata" / "train_config.yaml"
    checkpoint_metadata_hash = _sha256(metadata_path)

    selected = _parse_episode_selection(args.episodes, len(manifest["episodes"]))
    if args.num_episodes is not None:
        selected = selected[: args.num_episodes]
    episode_starts = np.cumsum([0] + [int(entry["lerobot_frame_count"]) for entry in manifest["episodes"][:-1]])
    root = Path(args.label_root)
    key = jax.random.key(args.seed)
    completed = 0
    for episode_index in selected:
        entry = manifest["episodes"][episode_index]
        label_path = root / entry["label_file"]
        chunks_path = root / entry["chunks_file"]
        if label_path.is_file() and not args.overwrite:
            existing = json.loads(label_path.read_text(encoding="utf-8"))
            parameters = existing.get("parameters", {})
            compatible = (
                existing.get("checkpoint_metadata_sha256") == checkpoint_metadata_hash
                and parameters.get("num_noises") == args.num_noises
                and parameters.get("num_steps") == args.num_steps
                and parameters.get("bandwidth") == args.bandwidth
                and parameters.get("action_slice") == [args.action_start, args.action_end]
            )
            artifacts_complete = (
                chunks_path.is_file()
                and (root / entry["plot_file"]).is_file()
                and (not args.write_video or (root / entry["video_file"]).is_file())
            )
            if compatible and artifacts_complete:
                print(f"Skipping completed episode {episode_index}: {entry['raw_episode_name']}")
                continue
            if not compatible:
                raise ValueError(f"Existing labels have incompatible metadata: {label_path}; pass --overwrite")
            print(f"Recomputing episode {episode_index} because one or more artifacts are missing")

        full_frame_count = int(entry["lerobot_frame_count"])
        frame_count = full_frame_count if args.smoke_frames is None else min(args.smoke_frames, full_frame_count)
        start_index = int(episode_starts[episode_index])
        chunks = np.empty(
            (frame_count, args.num_noises, config.model.action_horizon, config.model.action_dim),
            dtype=np.float32,
        )
        started = time.monotonic()
        frame_starts = range(0, frame_count, args.frame_batch_size)
        for local_frame in tqdm(frame_starts, desc=f"episode {episode_index}", leave=False):
            key, frame_key = jax.random.split(key)
            stop = min(local_frame + args.frame_batch_size, frame_count)
            samples = [dataset[start_index + frame] for frame in range(local_frame, stop)]
            chunks[local_frame:stop] = _sample_normalized_chunks(policy, samples, args, frame_key)
        if args.smoke_frames is not None:
            mean_noise_variance = float(np.mean(np.var(chunks, axis=1)))
            if mean_noise_variance <= 0.0:
                raise ValueError("Different flow noises produced identical action chunks")
            entropy = demospeedup.temporal_chunk_entropy(
                chunks[..., args.action_start : args.action_end], bandwidth=args.bandwidth
            )
            print(
                f"Smoke test passed: episode={episode_index}, frames={frame_count}, "
                f"mean_noise_variance={mean_noise_variance:.8f}, "
                f"entropy_range=[{entropy.min():.6f}, {entropy.max():.6f}]"
            )
            return
        entropy = demospeedup.temporal_chunk_entropy(
            chunks[..., args.action_start : args.action_end], bandwidth=args.bandwidth
        )
        result = demospeedup.cluster_precision_labels(
            entropy,
            min_cluster_size=5,
            contamination=0.1,
            random_state=42,
        )

        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        chunks_temporary = chunks_path.with_suffix(chunks_path.suffix + ".tmp")
        with chunks_temporary.open("wb") as stream:
            np.savez_compressed(stream, normalized_action_chunks=chunks.astype(np.float16))
        chunks_temporary.replace(chunks_path)
        label_body = {
            "schema_version": demospeedup.LABEL_SCHEMA_VERSION,
            "episode_index": episode_index,
            "raw_episode_name": entry["raw_episode_name"],
            "episode_length": frame_count,
            "fps": float(entry["fps"]),
            "checkpoint": str(checkpoint),
            "checkpoint_metadata_sha256": checkpoint_metadata_hash,
            "parameters": {
                "proxy_action_horizon": config.model.action_horizon,
                "num_noises": args.num_noises,
                "num_steps": args.num_steps,
                "bandwidth": args.bandwidth,
                "action_slice": [args.action_start, args.action_end],
                "isolation_forest_contamination": 0.1,
                "isolation_forest_random_state": 42,
                "hdbscan_min_cluster_size": 5,
                "noise_assignment": "nearest clustered frame in time",
            },
            "elapsed_seconds": time.monotonic() - started,
            "precision_fraction": float(np.mean(result["labels"] == demospeedup.PRECISION_LABEL)),
            "entropy_raw": entropy.tolist(),
            "entropy_clean": result["entropy_clean"].tolist(),
            "entropy_normalized": result["entropy_normalized"].tolist(),
            "time_normalized": result["time_normalized"].tolist(),
            "outlier_mask": result["outlier_mask"].astype(int).tolist(),
            "cluster_ids": result["cluster_ids"].tolist(),
            "labels": result["labels"].tolist(),
        }
        _write_json_atomic(label_path, label_body)
        _plot_episode(root / entry["plot_file"], entropy, result, float(entry["fps"]))
        if args.write_video:
            _write_overlay_video(
                root / entry["video_file"],
                Path(entry["raw_episode_path"]),
                result["entropy_normalized"],
                result["labels"],
                float(entry["fps"]),
            )
        completed += 1
        print(
            f"Completed episode {episode_index}: precision={label_body['precision_fraction']:.3f}, labels={label_path}"
        )
    print(f"Completed {completed} new episodes")


if __name__ == "__main__":
    main(tyro.cli(Args))
