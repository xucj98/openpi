"""Fixed per-dataset quotas for batches of concatenated LeRobot datasets."""

from collections.abc import Iterator, Sequence

import numpy as np
import torch


def _source_batches(size: int, quota: int, offset: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Consume each permutation in full, including batches that straddle two passes."""
    remaining = rng.permutation(size)
    while True:
        batch, remaining = remaining[:quota], remaining[quota:]
        if len(batch) < quota:
            remaining = rng.permutation(size)
            needed = quota - len(batch)
            if len(batch):
                # At most len(batch) of the next quota entries can collide with the tail.
                # Move those entries behind the others, keeping them for subsequent batches.
                head = remaining[:quota]
                overlap = np.isin(head, batch)
                head[:] = np.concatenate((head[~overlap], head[overlap]))
            batch = np.concatenate((batch, remaining[:needed]))
            remaining = remaining[needed:]
        yield batch + offset


class DatasetRatioSampler(torch.utils.data.Sampler[int]):
    """Build the same shuffled global batches on each rank, then return disjoint local indices."""

    def __init__(
        self,
        sizes: Sequence[int],
        ratios: Sequence[float],
        *,
        batch_size: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
    ):
        if len(ratios) != len(sizes):
            raise ValueError(f"Expected one dataset_ratios entry per repo_id ({len(sizes)}), got {len(ratios)}.")
        if not 0 <= rank < world_size:
            raise ValueError(f"Expected 0 <= rank < world_size, got rank={rank} and world_size={world_size}.")
        if batch_size <= 0 or batch_size % world_size:
            raise ValueError(f"Choose a positive batch_size divisible by the DDP world size ({world_size}).")
        fractions = np.asarray(ratios, dtype=float)
        if not np.all(fractions > 0) or not np.isclose(fractions.sum(), 1.0, rtol=0, atol=1e-8):
            raise ValueError("dataset_ratios must be positive fractions that sum to 1.")
        counts = fractions * batch_size
        quotas = np.rint(counts).astype(int)
        if np.any(quotas == 0) or quotas.sum() != batch_size or not np.allclose(counts, quotas, rtol=0, atol=1e-8):
            raise ValueError(
                f"batch_size={batch_size} and dataset_ratios={ratios} give counts {counts.tolist()}. "
                "Change batch_size or dataset_ratios so every dataset contributes a whole number of samples."
            )

        self._rng = np.random.default_rng(seed)
        self._streams = []
        offset = 0
        for i, (size, quota) in enumerate(zip(sizes, quotas, strict=True)):
            if size < quota:
                raise ValueError(
                    f"Dataset {i} has {size} usable samples but needs {quota} per global batch. "
                    f"Reduce batch_size or dataset_ratios[{i}] to avoid duplicates."
                )
            self._streams.append(_source_batches(size, int(quota), offset, self._rng))
            offset += size

        self._rank = rank
        self._world_size = world_size
        self._num_batches = sum(sizes) // batch_size
        self._local_batch_size = batch_size // world_size

    def __len__(self) -> int:
        return self._num_batches * self._local_batch_size

    def __iter__(self) -> Iterator[int]:
        # TorchDataLoader restarts its iterator after each epoch. Keep each source's
        # cursor across restarts: their permutations rarely end at the same time.
        for _ in range(self._num_batches):
            batch = np.concatenate([next(stream) for stream in self._streams])
            self._rng.shuffle(batch)
            yield from batch[self._rank :: self._world_size].tolist()
