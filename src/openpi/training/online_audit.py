"""Evidence for detached B30 snapshots, exact continuation and resident inference."""

from collections import defaultdict
from functools import partial
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np


def positions(n):
    return (0, n // 7, n // 3, n // 2, 2 * n // 3, n - 1)


def points(tree):
    """Read a fixed set of scalar coordinates from every physical parameter leaf."""
    output = []
    for leaf in jax.tree.leaves(tree):
        a = jnp.reshape(leaf, (-1,))
        n = a.shape[0]
        ix = jnp.asarray(positions(n))
        output.append(a[ix].astype(jnp.float32))
    return jnp.stack(output)


@partial(jax.jit, static_argnums=1)
def local_points(arrays, offsets):
    """Each invocation has only single-device inputs. No flatten across FSDP shards."""
    return jnp.concatenate(
        [x.reshape(-1)[jnp.asarray(ix)].astype(jnp.float32) for x, ix in zip(arrays, offsets, strict=True)]
    )


def routes(leaves):
    groups = defaultdict(list)
    for row, leaf in enumerate(leaves):
        coords = [np.unravel_index(i, leaf.shape) for i in positions(leaf.size)]
        remaining = set(range(len(coords)))
        for shard in leaf.addressable_shards:
            bounds = [s.indices(n) for s, n in zip(shard.index, leaf.shape, strict=True)]
            if any(stride != 1 for _, _, stride in bounds):
                raise ValueError("Expected contiguous shards")
            indices = []
            slots = []
            for col in sorted(remaining):
                pairs = list(zip(coords[col], bounds, strict=True))
                if all(a <= i < b for i, (a, b, _) in pairs):
                    local = tuple(i - a for i, (a, _, _) in pairs)
                    indices.append(int(np.ravel_multi_index(local, shard.data.shape)))
                    slots.append(6 * row + col)
                    remaining.remove(col)
            if indices:
                groups[shard.device].append((shard.data, tuple(indices), slots))
            if not remaining:
                break
        if remaining:
            raise ValueError("Training coordinates are not addressable on this host")
    for batch in groups.values():
        arrays, offsets, destinations = zip(*batch, strict=True)
        yield arrays, offsets, [index for group in destinations for index in group]


def sample(tree):
    leaves = jax.tree.leaves(tree)
    output = np.empty(len(leaves) * 6, dtype=np.float32)
    pending = [(slots, local_points(arrays, offsets)) for arrays, offsets, slots in routes(leaves)]
    for slots, values in pending:
        output[slots] = np.asarray(values)
    return output.reshape(-1, 6)


def point_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<f4").tobytes()).hexdigest()


def host_points(tree):
    rows = []
    for leaf in jax.tree.leaves(tree):
        a = np.asarray(leaf).reshape(-1)
        n = len(a)
        rows.append(a[list(positions(n))].astype(np.float32))
    return point_hash(rows)


def live(state):
    from openpi.training.online_checkpoint import counts

    return {
        "counts": list(counts(state)),
        "raw": point_hash(sample(state.params)),
        "adam": point_hash(sample(state.opt_state)),
        "ema": point_hash(sample(state.ema_params)),
    }


def host(state):
    from openpi.training.online_checkpoint import counts

    return {
        "counts": list(counts(state)),
        "raw": host_points(state.params),
        "adam": host_points(state.opt_state),
        "ema": host_points(state.ema_params),
    }


def floats(state):
    for section, tree in (("adam", state.opt_state), ("ema", state.ema_params)):
        for a in jax.tree.leaves(tree):
            if jnp.issubdtype(a.dtype, jnp.floating):
                if a.dtype != np.float32:
                    raise ValueError("Expected a full precision continuation")
                yield section, np.asarray(a).reshape(-1)


BLOCK = 1 << 20


def preserve(file, state, packed):
    """Keep the low half and the rounding carry for each FP32 word in the compact pair."""
    import sys

    if sys.byteorder != "little":
        raise ValueError("Expected little endian float storage")
    stats = {k: {"words": 0, "changed": 0, "max_error": 0.0} for k in ("adam", "ema")}
    with file.open("xb") as stream:
        for (kind, x), (other, y) in zip(floats(state), floats(packed), strict=True):
            if kind != other or x.shape != y.shape:
                raise ValueError("Different compact storage layout")
            metrics = stats[kind]
            for start in range(0, x.size, BLOCK):
                a = x[start : start + BLOCK]
                b = y[start : start + BLOCK]
                if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                    raise ValueError("Invalid checkpoint value")
                original = a.view(np.uint32)
                rounded = b.view(np.uint32)
                carry = (rounded >> 16) - (original >> 16)
                if np.any(carry > 1) or np.any(rounded & 65535):
                    raise ValueError("Unexpected bfloat16 rounding")
                stream.write(original.astype("<u2").tobytes())
                stream.write(np.packbits(carry.astype(np.uint8)).tobytes())
                metrics["words"] += int(a.size)
                metrics["changed"] += int(np.count_nonzero(original != rounded))
                metrics["max_error"] = max(metrics["max_error"], float(np.max(np.abs(a - b))))
        stream.flush()
        import os

        os.fsync(stream.fileno())
    return stats


def expand(file, state):
    """Restore every original bit from the rounded pair before taking another optimizer step."""
    import dataclasses

    def recover(x):
        if not jnp.issubdtype(x.dtype, jnp.floating):
            return x
        if x.dtype != np.float32:
            raise ValueError("Unexpected continuation dtype")
        words = np.asarray(x).reshape(-1).view(np.uint32).copy()
        for start in range(0, words.size, BLOCK):
            part = words[start : start + BLOCK]
            n = len(part)
            low = np.frombuffer(stream.read(2 * n), dtype="<u2")
            bits = np.frombuffer(stream.read((n + 7) // 8), dtype=np.uint8)
            if low.size != n or bits.size != (n + 7) // 8 or np.any(part & 65535):
                raise ValueError("Incomplete recovery data or incompatible storage")
            carry = np.unpackbits(bits, count=n).astype(np.uint32)
            part[:] = (part - (carry << 16)) | low
        return jax.device_put(words.view(np.float32).reshape(x.shape), x.sharding)

    with file.open("rb") as stream:
        # Replace arrays progressively on CPU. GPU restoration uses the Orbax host template.
        result = dataclasses.replace(
            state, opt_state=jax.tree.map(recover, state.opt_state), ema_params=jax.tree.map(recover, state.ema_params)
        )
        if stream.read(1):
            raise ValueError("Trailing continuation data")
    return jax.block_until_ready(result)


def pack(path, snapshot, key):
    from openpi.training import online_checkpoint as ck

    base = ck.fingerprint(snapshot, key)
    probe = host(snapshot)
    compact = ck.cast_moments_and_ema(ck.cast_moments_and_ema(snapshot, jnp.bfloat16), jnp.float32)
    difference = preserve(path, snapshot, compact)
    return compact, {"live": base, "samples": probe, "difference": difference, "bytes": path.stat().st_size}


def validate(path, state, key):
    from openpi.training import online_checkpoint as ck

    report = json.loads((path / "metadata/online.json").read_bytes())
    proof = report["continuation"]
    if proof["live"] != proof["after_write"] or proof["bytes"] != (path / "precision.bin").stat().st_size:
        raise ValueError("Detached snapshot or recovery size changed")
    if ck.fingerprint(state, key) != report["state"]:
        raise ValueError("Compact state readback differs")
    restored = expand(path / "precision.bin", state)
    if ck.fingerprint(restored, key) != proof["live"] or live(restored) != proof["samples"]:
        raise ValueError("Full precision continuation differs")
    return restored
