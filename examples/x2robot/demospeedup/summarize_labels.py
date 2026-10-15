"""Audit completed label files and write dataset-level summaries."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import numpy as np
import tyro

import openpi.demospeedup as demospeedup


@dataclasses.dataclass(frozen=True)
class Args:
    label_root: str
    require_complete: bool = False
    extreme_fraction: float = 0.05


def main(args: Args) -> None:
    root = Path(args.label_root)
    manifest = demospeedup.load_manifest(root)
    rows = []
    missing = []
    for entry in manifest["episodes"]:
        label_path = root / entry["label_file"]
        if not label_path.is_file():
            missing.append(int(entry["episode_index"]))
            continue
        body = json.loads(label_path.read_text(encoding="utf-8"))
        labels = np.asarray(body["labels"], dtype=np.int8)
        expected = int(entry["lerobot_frame_count"])
        if labels.shape != (expected,):
            raise ValueError(
                f"Episode {entry['episode_index']} label length {labels.shape} does not match ({expected},)"
            )
        precision_fraction = float(np.mean(labels == demospeedup.PRECISION_LABEL))
        theoretical_compression = 1.0 / (precision_fraction / 2.0 + (1.0 - precision_fraction) / 4.0)
        rows.append(
            {
                "episode_index": int(entry["episode_index"]),
                "raw_episode_name": entry["raw_episode_name"],
                "frames": expected,
                "precision_fraction": precision_fraction,
                "casual_fraction": 1.0 - precision_fraction,
                "theoretical_compression": theoretical_compression,
                "extreme_distribution": precision_fraction < args.extreme_fraction
                or precision_fraction > 1.0 - args.extreme_fraction,
            }
        )
    if args.require_complete and missing:
        raise FileNotFoundError(f"Missing {len(missing)} label files; first indices: {missing[:20]}")

    output = {
        "schema_version": 1,
        "manifest": str(root / "manifest.json"),
        "episode_count": len(manifest["episodes"]),
        "completed_count": len(rows),
        "missing_episode_indices": missing,
        "mean_precision_fraction": float(np.mean([row["precision_fraction"] for row in rows])) if rows else None,
        "extreme_episode_indices": [row["episode_index"] for row in rows if row["extreme_distribution"]],
        "episodes": rows,
    }
    (root / "summary.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["episode_index"])
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Completed labels: {len(rows)}/{len(manifest['episodes'])}; missing={len(missing)}; "
        f"extreme={len(output['extreme_episode_indices'])}"
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
