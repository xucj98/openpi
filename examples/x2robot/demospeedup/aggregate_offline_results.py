"""Aggregate independently generated offline results for the four strategies."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path
from typing import Any

import tyro


@dataclasses.dataclass(frozen=True)
class Args:
    original: str
    fixed2: str
    dtw: str
    demospeedup: str
    output_dir: str = "offline_test_results/comparison"


def _load(name: str, directory: str) -> dict[str, Any]:
    path = Path(directory) / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} metrics: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not payload.get("episodes") or not payload.get("aggregate"):
        raise ValueError(f"Empty or invalid metrics file: {path}")
    return payload


def main(args: Args) -> None:
    strategies = {
        "original": _load("original", args.original),
        "fixed2": _load("fixed2", args.fixed2),
        "dtw": _load("dtw", args.dtw),
        "demospeedup": _load("demospeedup", args.demospeedup),
    }
    episode_sets = {name: {item["episode"] for item in body["episodes"]} for name, body in strategies.items()}
    common = set.intersection(*episode_sets.values())
    if any(episodes != common for episodes in episode_sets.values()):
        counts = {name: len(episodes) for name, episodes in episode_sets.items()}
        raise ValueError(f"Offline result episode sets differ: counts={counts}, common={len(common)}")

    metric_names = sorted(set.intersection(*(set(body["aggregate"]) for body in strategies.values())))
    rows = [
        {
            "strategy": name,
            "episodes": len(common),
            **{metric: body["aggregate"][metric] for metric in metric_names},
        }
        for name, body in strategies.items()
    ]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "comparison.json").write_text(
        json.dumps(
            {
                "episodes": sorted(common),
                "source_metadata": {name: body.get("metadata", {}) for name, body in strategies.items()},
                "metrics": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    header = ["strategy", "episodes", *metric_names]
    lines = [
        "# Put-in-Box offline comparison",
        "",
        "This report evaluates policies on logged expert observations. It cannot establish closed-loop robot success, safety, or real completion-time speedup.",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in rows:
        values = [str(row["strategy"]), str(row["episodes"])] + [f"{float(row[name]):.6g}" for name in metric_names]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "The DemoSpeedup MAE uses its label-selected future target times. Legacy fixed-2x and DTW metrics retain their existing evaluator semantics and are explanatory controls.",
            "",
            "Checkpoint/config/norm-stat hashes are retained in `comparison.json`; identical historical control norm stats must be reported as a caveat.",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Aggregated {len(common)} common episodes into {output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Args))
