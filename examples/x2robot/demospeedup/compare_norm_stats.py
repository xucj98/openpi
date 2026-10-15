"""Compare original and RBD normalization statistics in the executed action slice."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import tyro

from openpi.shared import normalize


@dataclasses.dataclass(frozen=True)
class Args:
    original: str
    accelerated: str
    action_start: int = 14
    action_end: int = 28


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args: Args) -> None:
    original_path = Path(args.original) / "norm_stats.json"
    accelerated_path = Path(args.accelerated) / "norm_stats.json"
    original = normalize.load(original_path.parent)
    accelerated = normalize.load(accelerated_path.parent)
    action_slice = slice(args.action_start, args.action_end)
    differences = {}
    for field in ("mean", "std", "q01", "q99"):
        original_value = getattr(original["actions"], field)
        accelerated_value = getattr(accelerated["actions"], field)
        if original_value is None or accelerated_value is None:
            raise ValueError(f"Missing action statistic {field}")
        differences[field] = float(
            np.max(np.abs(np.asarray(original_value)[action_slice] - np.asarray(accelerated_value)[action_slice]))
        )
    if max(differences.values()) == 0.0:
        raise ValueError(
            "Executed action statistics are exactly identical; verify compute_norm_stats used the RBD loader"
        )
    print(f"original_sha256={_hash(original_path)}")
    print(f"accelerated_sha256={_hash(accelerated_path)}")
    print(f"actions[{args.action_start}:{args.action_end}] max_abs_differences={differences}")


if __name__ == "__main__":
    main(tyro.cli(Args))
