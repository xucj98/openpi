"""B30 continuation with native loss and eight logical DataLoader augmentation streams."""

import dataclasses
import hashlib
import random

import jax.numpy as jnp
import numpy as np

BASE_SEED = 6909045637428952499


@dataclasses.dataclass(frozen=True)
class Constant:
    def create(self):
        return lambda count: jnp.full_like(count, 2.5e-6, dtype=jnp.float32)


def train(cfg, state, key, batch):
    from scripts.train import train_step

    updated, metrics = train_step(cfg, key, state, batch[:2])
    return updated, {**metrics, "lr": cfg.lr_schedule.create()(state.opt_state[1][2].count)}


def advance(py, rng, count):
    # Match ArxInputs._mask_states, the label draw, and the three position offsets.
    for _ in range(count):
        py.random()
        py.random()
        if py.random() < 0.3:
            py.randint(1, 3)
        py.random()
    rng.rand(count, 3)


def identity(py_state, np_state):
    h = hashlib.sha256(repr(py_state).encode())
    h.update(np_state[1].tobytes())
    h.update(repr((np_state[0], *np_state[2:])).encode())
    return h.hexdigest()


class Streams:
    """Prefetch may run in any order. Recover streams from the committed batch index only."""

    def __init__(self, cursor):
        from torch.utils.data._utils.worker import _generate_state

        self.next = cursor
        self.streams = []
        for worker in range(8):
            py = random.Random(BASE_SEED + worker)
            rng = np.random.RandomState(_generate_state(BASE_SEED, worker))
            advance(py, rng, ((cursor + 7 - worker) // 8) * 96)
            self.streams.append((py, rng))

    def batch(self, cursor):
        if cursor != self.next:
            raise ValueError("Missing or reordered virtual worker batch")
        py, rng = self.streams[cursor % 8]
        states = py.getstate(), rng.get_state()
        advance(py, rng, 96)
        self.next += 1
        return states, identity(py.getstate(), rng.get_state())


def decode_batch(requests, states, expected, transform):
    from openpi.training import online_data

    if len(requests) != 96 or any(r["sample"]["source"] != "b30" for r in requests):
        raise ValueError("Unexpected non-original training row")
    random.setstate(states[0])
    np.random.set_state(states[1])
    items = []
    for request in requests:
        raw, valid = online_data.window(request)
        items.append((transform(raw), valid, request["sample"]))
    if identity(random.getstate(), np.random.get_state()) != expected:
        raise ValueError("Augmentation stream disagrees with original ARX draw sequence")
    return online_data.collate(items)


def compact_host(snapshot):
    """Round only the detached checkpoint copy. Keep the live FP32 accumulators intact."""
    from openpi.training import online_checkpoint as checkpoint

    packed = checkpoint.cast_moments_and_ema(snapshot, jnp.bfloat16)
    return checkpoint.cast_moments_and_ema(packed, jnp.float32)
