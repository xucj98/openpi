"""Strict entropy-guided DemoSpeedup utilities.

This module deliberately contains no robot-control code.  It is shared by the
offline labelling tools and by the training data pipeline so that label
semantics and integer downsampling stay identical.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import json
import logging
import math
from pathlib import Path
from typing import Any, SupportsIndex

import numpy as np
from scipy.special import logsumexp

from openpi import transforms

LABEL_SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1
PRECISION_LABEL = 0
CASUAL_LABEL = 1


def _as_scalar_int(value: Any) -> int:
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def validate_rates(precision_rate: int, casual_rate: int) -> None:
    if isinstance(precision_rate, bool) or not isinstance(precision_rate, int) or precision_rate <= 0:
        raise ValueError(f"precision_rate must be a positive integer, got {precision_rate!r}")
    if isinstance(casual_rate, bool) or not isinstance(casual_rate, int) or casual_rate <= 0:
        raise ValueError(f"casual_rate must be a positive integer, got {casual_rate!r}")
    if casual_rate < precision_rate:
        raise ValueError(
            f"casual_rate ({casual_rate}) must be greater than or equal to precision_rate ({precision_rate})"
        )


def select_action_indices(
    labels: Sequence[int] | np.ndarray,
    action_horizon: int,
    precision_rate: int = 2,
    casual_rate: int = 4,
) -> np.ndarray:
    """Select integer action indices without skipping an upcoming precision region.

    LeRobot action chunks include the action at the current converted frame.
    The first accelerated target is therefore index ``rate - 1``: all-precision
    labels produce 1, 3, 5, ... and all-casual labels produce 3, 7, 11, ....
    """
    validate_rates(precision_rate, casual_rate)
    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {action_horizon}")
    labels_array = np.asarray(labels)
    if labels_array.ndim != 1:
        raise ValueError(f"labels must be one-dimensional, got shape {labels_array.shape}")
    if labels_array.size == 0:
        raise ValueError("labels must not be empty")
    if not np.all(np.isin(labels_array, [PRECISION_LABEL, CASUAL_LABEL])):
        invalid = np.unique(labels_array[~np.isin(labels_array, [PRECISION_LABEL, CASUAL_LABEL])])
        raise ValueError(f"labels must contain only 0 (precision) or 1 (casual), got {invalid.tolist()}")

    selected: list[int] = []
    cursor = -1
    for _ in range(action_horizon):
        next_index = cursor + 1
        if next_index >= labels_array.size:
            raise ValueError(
                f"label window is too short for horizon={action_horizon}; selected={selected}, length={labels_array.size}"
            )
        if labels_array[next_index] == PRECISION_LABEL:
            rate = precision_rate
        else:
            casual_end = min(cursor + casual_rate + 1, labels_array.size)
            upcoming = labels_array[next_index:casual_end]
            # A casual jump must not leap over a precision boundary.
            rate = precision_rate if np.any(upcoming == PRECISION_LABEL) else casual_rate
        cursor += rate
        if cursor >= labels_array.size:
            raise ValueError(
                f"label window is too short for horizon={action_horizon}; next index={cursor}, length={labels_array.size}"
            )
        selected.append(cursor)
    return np.asarray(selected, dtype=np.int64)


@dataclasses.dataclass(frozen=True)
class DemoSpeedupInputs(transforms.DataTransformFn):
    """Apply strict label-guided integer downsampling to one training sample."""

    action_horizon: int
    precision_rate: int = 2
    casual_rate: int = 4

    def __post_init__(self) -> None:
        validate_rates(self.precision_rate, self.casual_rate)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if "actions" not in data:
            return data
        if "_demospeedup_labels" not in data:
            raise ValueError("DemoSpeedup sample is missing _demospeedup_labels")
        actions = np.asarray(data["actions"])
        labels = np.asarray(data["_demospeedup_labels"])
        indices = select_action_indices(
            labels,
            self.action_horizon,
            precision_rate=self.precision_rate,
            casual_rate=self.casual_rate,
        )
        if actions.ndim != 2:
            raise ValueError(f"actions must have shape (horizon, dim), got {actions.shape}")
        if indices[-1] >= actions.shape[0]:
            raise ValueError(f"selected action index {indices[-1]} exceeds action length {actions.shape[0]}")
        data["actions"] = actions[indices]
        if "actions_is_pad" in data:
            pad = np.asarray(data["actions_is_pad"])
            if pad.ndim != 1 or pad.shape[0] != actions.shape[0]:
                raise ValueError(f"actions_is_pad must match action length {actions.shape[0]}, got shape {pad.shape}")
            data["actions_is_pad"] = pad[indices]
        data["_demospeedup_indices"] = indices
        return data


def gaussian_kde_entropy(samples: np.ndarray, bandwidth: float = 1.0) -> float:
    """Return the plug-in Gaussian KDE entropy estimate for ``(samples, dims)``."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError(f"samples must have shape (n>=2, d>=1), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("samples contain NaN or Inf")
    if bandwidth <= 0 or not math.isfinite(bandwidth):
        raise ValueError(f"bandwidth must be finite and positive, got {bandwidth}")
    squared_distance = np.sum((values[:, None, :] - values[None, :, :]) ** 2, axis=-1)
    dims = values.shape[1]
    log_kernel = (
        -0.5 * squared_distance / bandwidth**2 - dims * math.log(bandwidth) - 0.5 * dims * math.log(2.0 * math.pi)
    )
    log_density = logsumexp(log_kernel, axis=1) - math.log(values.shape[0])
    return float(-np.mean(log_density))


def temporal_chunk_entropy(chunks: np.ndarray, bandwidth: float = 1.0) -> np.ndarray:
    """Aggregate overlapping stochastic chunks and estimate entropy per target time.

    ``chunks`` has shape ``(time, noises, horizon, action_dims)``.  At target
    time ``t`` predictions from every source chunk ``s`` where ``s <= t`` and
    ``t - s < horizon`` are pooled before fitting the KDE.
    """
    values = np.asarray(chunks)
    if values.ndim != 4:
        raise ValueError(f"chunks must have shape (T, N, K, D), got {values.shape}")
    time_steps, noise_count, horizon, action_dims = values.shape
    if time_steps == 0 or noise_count < 2 or horizon == 0 or action_dims == 0:
        raise ValueError(f"invalid chunk shape {values.shape}")
    entropies = np.empty(time_steps, dtype=np.float64)
    for target in range(time_steps):
        source_start = max(0, target - horizon + 1)
        pooled = np.concatenate(
            [values[source, :, target - source, :] for source in range(source_start, target + 1)], axis=0
        )
        entropies[target] = gaussian_kde_entropy(pooled, bandwidth=bandwidth)
    return entropies


def standardize(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    std = float(np.std(array))
    if std < 1e-12:
        return np.zeros_like(array)
    return (array - np.mean(array)) / std


def replace_isolation_forest_outliers(
    entropy: np.ndarray,
    *,
    contamination: float = 0.1,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace entropy outliers by interpolation over inlier time points."""
    from sklearn.ensemble import IsolationForest

    values = np.asarray(entropy, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(f"entropy must be a one-dimensional array with at least two values, got {values.shape}")
    detector = IsolationForest(contamination=contamination, random_state=random_state)
    outlier_mask = detector.fit_predict(values[:, None]) == -1
    clean = values.copy()
    inlier_indices = np.flatnonzero(~outlier_mask)
    if inlier_indices.size == 0:
        raise ValueError("IsolationForest marked every entropy value as an outlier")
    if np.any(outlier_mask):
        outlier_indices = np.flatnonzero(outlier_mask)
        clean[outlier_indices] = np.interp(outlier_indices, inlier_indices, values[inlier_indices])
    return clean, outlier_mask


def cluster_precision_labels(
    entropy: np.ndarray,
    *,
    min_cluster_size: int = 5,
    contamination: float = 0.1,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Run IsolationForest + standardized time/entropy HDBSCAN clustering."""
    from sklearn.cluster import HDBSCAN

    raw = np.asarray(entropy, dtype=np.float64)
    clean, outliers = replace_isolation_forest_outliers(raw, contamination=contamination, random_state=random_state)
    time_normalized = standardize(np.arange(raw.size, dtype=np.float64))
    entropy_normalized = standardize(clean)
    features = np.stack([time_normalized, entropy_normalized], axis=1)
    cluster_ids = HDBSCAN(min_cluster_size=min_cluster_size, copy=False).fit_predict(features).astype(np.int64)
    valid_clusters = np.unique(cluster_ids[cluster_ids >= 0])
    if valid_clusters.size == 0:
        raise ValueError("HDBSCAN produced no clusters; inspect the episode or lower min_cluster_size explicitly")

    labels = np.full(raw.size, -1, dtype=np.int8)
    for cluster_id in valid_clusters:
        mask = cluster_ids == cluster_id
        labels[mask] = PRECISION_LABEL if float(np.mean(entropy_normalized[mask])) < 0.0 else CASUAL_LABEL

    # HDBSCAN noise points inherit the nearest clustered point in time.  This
    # avoids task-specific hard-coded prefixes while keeping every frame binary.
    noise_indices = np.flatnonzero(labels < 0)
    clustered_indices = np.flatnonzero(labels >= 0)
    for index in noise_indices:
        nearest = clustered_indices[np.argmin(np.abs(clustered_indices - index))]
        labels[index] = labels[nearest]

    return {
        "entropy_clean": clean,
        "entropy_normalized": entropy_normalized,
        "time_normalized": time_normalized,
        "outlier_mask": outliers,
        "cluster_ids": cluster_ids,
        "labels": labels,
    }


def load_manifest(label_root: str | Path) -> dict[str, Any]:
    root = Path(label_root)
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"DemoSpeedup manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported DemoSpeedup manifest schema {payload.get('schema_version')!r}; "
            f"expected {MANIFEST_SCHEMA_VERSION}"
        )
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"Manifest {path} has no episodes")
    return payload


def _dataset_meta(dataset: Any) -> Any | None:
    current = dataset
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if hasattr(current, "meta"):
            return current.meta
        current = getattr(current, "_dataset", None)
    return None


class DemoSpeedupDataset:
    """Inject an audited future label window into every LeRobot sample."""

    def __init__(
        self,
        dataset: Any,
        label_root: str | Path,
        *,
        action_horizon: int,
        precision_rate: int = 2,
        casual_rate: int = 4,
        strict: bool = True,
        expected_repo_id: str | None = None,
    ):
        validate_rates(precision_rate, casual_rate)
        self._dataset = dataset
        self._root = Path(label_root)
        self._strict = strict
        self._window = action_horizon * casual_rate
        self._manifest = load_manifest(self._root)
        manifest_episodes = self._manifest["episodes"]
        manifest_indices = [int(entry["episode_index"]) for entry in manifest_episodes]
        expected_indices = list(range(len(manifest_episodes)))
        if manifest_indices != expected_indices:
            raise ValueError(
                "DemoSpeedup manifest episode indices must be contiguous and ordered from zero; "
                f"got {manifest_indices[:10]}{'...' if len(manifest_indices) > 10 else ''}"
            )
        manifest_repo = self._manifest.get("repo_id")
        if expected_repo_id is not None and manifest_repo != expected_repo_id:
            raise ValueError(f"Manifest repo_id {manifest_repo!r} does not match data repo_id {expected_repo_id!r}")

        self._labels: dict[int, np.ndarray] = {}
        seen_names: set[str] = set()
        for entry in self._manifest["episodes"]:
            episode_index = int(entry["episode_index"])
            episode_name = str(entry["raw_episode_name"])
            if episode_index in self._labels:
                raise ValueError(f"Duplicate episode_index {episode_index} in DemoSpeedup manifest")
            if episode_name in seen_names:
                raise ValueError(f"Duplicate raw_episode_name {episode_name!r} in DemoSpeedup manifest")
            seen_names.add(episode_name)
            label_path = self._root / entry["label_file"]
            if not label_path.is_file():
                if strict:
                    raise FileNotFoundError(f"Missing DemoSpeedup labels: {label_path}")
                logging.warning("Missing DemoSpeedup labels: %s", label_path)
                continue
            body = json.loads(label_path.read_text(encoding="utf-8"))
            if body.get("schema_version") != LABEL_SCHEMA_VERSION:
                raise ValueError(f"Unsupported label schema in {label_path}: {body.get('schema_version')!r}")
            if int(body.get("episode_index", -1)) != episode_index:
                raise ValueError(f"Episode index mismatch in {label_path}")
            if body.get("raw_episode_name") != episode_name:
                raise ValueError(
                    f"Raw episode name mismatch in {label_path}: "
                    f"label={body.get('raw_episode_name')!r}, manifest={episode_name!r}"
                )
            labels = np.asarray(body.get("labels"), dtype=np.int8)
            expected_length = int(entry["lerobot_frame_count"])
            if int(body.get("episode_length", -1)) != expected_length:
                raise ValueError(
                    f"Episode length metadata mismatch in {label_path}: "
                    f"label={body.get('episode_length')!r}, manifest={expected_length}"
                )
            if labels.ndim != 1 or labels.size != expected_length:
                raise ValueError(
                    f"Label length mismatch for episode {episode_index}: {labels.shape}, expected ({expected_length},)"
                )
            if not np.all(np.isin(labels, [PRECISION_LABEL, CASUAL_LABEL])):
                raise ValueError(f"Non-binary labels in {label_path}")
            self._labels[episode_index] = labels

        meta = _dataset_meta(dataset)
        if meta is not None and hasattr(meta, "episodes"):
            if len(meta.episodes) != len(self._manifest["episodes"]):
                raise ValueError(
                    "Dataset/manifest episode count mismatch: "
                    f"dataset={len(meta.episodes)}, manifest={len(self._manifest['episodes'])}"
                )
            for entry in self._manifest["episodes"]:
                episode_index = int(entry["episode_index"])
                if episode_index >= len(meta.episodes):
                    raise ValueError(f"Manifest episode {episode_index} is outside dataset metadata")
                actual_length = _as_scalar_int(meta.episodes[episode_index]["length"])
                expected_length = int(entry["lerobot_frame_count"])
                if actual_length != expected_length:
                    raise ValueError(
                        f"Dataset/manifest length mismatch for episode {episode_index}: "
                        f"dataset={actual_length}, manifest={expected_length}"
                    )
        if strict and len(self._labels) != len(self._manifest["episodes"]):
            raise ValueError("Strict DemoSpeedup loading requires labels for every manifest episode")

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: SupportsIndex) -> Any:
        sample = self._dataset[index]
        episode_index = _as_scalar_int(sample["episode_index"])
        frame_index = _as_scalar_int(sample["frame_index"])
        labels = self._labels.get(episode_index)
        if labels is None:
            raise ValueError(f"No DemoSpeedup labels for episode {episode_index}")
        if frame_index < 0 or frame_index >= labels.size:
            raise ValueError(
                f"Frame index {frame_index} is outside labels for episode {episode_index} (length={labels.size})"
            )
        stop = frame_index + self._window
        window = labels[frame_index:stop]
        if window.size < self._window:
            window = np.pad(window, (0, self._window - window.size), mode="edge")
        sample = dict(sample)
        sample["_demospeedup_labels"] = window
        return sample
