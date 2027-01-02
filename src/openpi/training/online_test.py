"""Tests for online batches, supervision traces, and checkpoint layout selection."""

from concurrent.futures import Future

import numpy as np
import pytest

from openpi.training import online_checkpoint
from openpi.training import online_data
from openpi.training import online_worker


@pytest.mark.parametrize(
    ("layout", "expected"), [(None, (4, 24)), ("2x32", (2, 32)), ("2x24", (2, 24)), ("4x24", (4, 24))]
)
def test_training_shape(layout, expected):
    assert online_checkpoint.training_shape({} if layout is None else {"online_layout": layout}) == expected


def test_invalid_shape():
    with pytest.raises(ValueError, match="layout"):
        online_checkpoint.training_shape({"online_layout": "other"})


def test_batch_trace_and_bit_order(monkeypatch):
    samples = [{"uid": "first", "valid": 5}, {"uid": "second", "valid": 2}]
    mask = np.array([[True, False, True], [False, True, False]])
    readers = online_worker.Readers.__new__(online_worker.Readers)
    readers.static = False
    readers.batch_size = 2
    readers.pending = {}
    with pytest.raises(ValueError, match="prefetch"):
        readers.prepare(1, [])
    tasks = [Future(), Future()]
    for task, sample in zip(tasks, samples, strict=True):
        task.set_result(sample)
    monkeypatch.setattr(online_data, "collate", lambda rows: ((None, None, mask), rows))
    readers.pending[1] = (tasks, samples)
    assert readers.take(1)[1] == samples
    readers.pending[2] = (tasks, samples[::-1])
    with pytest.raises(ValueError, match="order"):
        readers.take(2)
    mask[0, 1] = True
    readers.pending[3] = (tasks, samples)
    with pytest.raises(ValueError, match="mask"):
        readers.take(3)


def test_pack_is_exactly_the_state_used_for_the_next_update():
    import functools

    import flax.struct
    import jax
    import jax.numpy as jnp
    import optax

    @flax.struct.dataclass
    class State:
        params: jax.Array
        opt_state: tuple
        ema_params: jax.Array

    tx = optax.adamw(learning_rate=2.5e-6, b2=0.95, weight_decay=1e-10)
    x = jnp.linspace(-1.125, 1.25, 4096)
    original = State(x, tx.init(x), jnp.sin(x))
    gradients = jnp.cos(x)

    @jax.jit
    def advance(state, grads):
        delta, opt_state = tx.update(grads, state.opt_state, state.params)
        params = optax.apply_updates(state.params, delta)
        return State(params, opt_state, 0.99 * state.ema_params + 0.01 * params)

    updated = advance(original, gradients)
    raw = np.asarray(updated.params).copy()
    with pytest.raises(ValueError, match="Lossy checkpoint at optimizer"):
        online_checkpoint.checked_storage(online_checkpoint.capture(updated.opt_state), "optimizer")
    layouts = jax.tree.map(lambda value: value.sharding, updated)
    live = online_checkpoint.compact_for_training(layouts)(updated)
    saved = online_checkpoint.capture(live)
    np.testing.assert_array_equal(raw, saved.params)
    assert int(saved.opt_state[0].count) == 1
    restore = functools.partial(online_checkpoint.as_float, dtype=jnp.float32)
    reloaded = State(
        saved.params.copy(),
        restore(online_checkpoint.checked_storage(saved.opt_state, "optimizer")),
        restore(online_checkpoint.checked_storage(saved.ema_params, "ema")),
    )
    assert online_checkpoint.tree_digest(live) == online_checkpoint.tree_digest(reloaded)
    first = advance(live, -gradients)
    resumed = advance(reloaded, -gradients)
    assert int(resumed.opt_state[0].count) == 2
    assert online_checkpoint.tree_digest(first) == online_checkpoint.tree_digest(resumed)


def test_exact_storage_keeps_all_finite_bfloat16_patterns():
    import jax.numpy as jnp

    bits = np.arange(65536, dtype=np.uint16)
    finite = bits[(bits & 0x7F80) != 0x7F80].view(jnp.bfloat16)
    encoded = online_checkpoint.checked_storage(finite.astype(np.float32), "ema")
    np.testing.assert_array_equal(encoded.view(np.uint16), finite.view(np.uint16))


def test_b30_window_clamps_and_new_targets_remain_masked(monkeypatch):
    values = np.arange(42 * 28).reshape(42, 28).astype(np.float32)
    monkeypatch.setattr(online_data, "load_json_data", lambda *args: (values, values, 12.5, 42))
    sample = {"source": "b30", "center": 30, "stop": 41, "valid": (1 << 30) - 1, "instruction": "original"}
    req = {"directory": ".", "frames": 42, "sample": sample, "checksums": {}}
    original, mask = online_data.window(req, images=False)
    assert mask.all()
    assert original["actions_is_pad"].sum() == 19
    np.testing.assert_array_equal(original["actions"], values[np.minimum(31 + np.arange(30), 41)])
    np.testing.assert_array_equal(original["state"], values[27:34])
    with pytest.raises(ValueError, match="complete"):
        online_data.window(req | {"sample": sample | {"stop": 39}}, images=False)
    for source in ("old", "fifo"):
        item, mask = online_data.window(req | {"sample": sample | {"source": source, "valid": 7}}, images=False)
        assert mask.sum() == 3
        assert not item["actions"][11:].any()


def test_policy_evicts_before_restore_without_changing_version(tmp_path, monkeypatch):
    from collections import OrderedDict

    from openpi.policies import versions

    sampler = versions.Versions.__new__(versions.Versions)
    a, b, c = [tmp_path / k for k in "abc"]
    sampler.active = b
    sampler.host_bank = OrderedDict([(a, object()), (b, object())])

    def fail_on_load(path):
        assert path == c
        assert list(sampler.host_bank) == [b]
        raise RuntimeError("incomplete load")

    monkeypatch.setattr(versions.checkpoint_metadata, "load_train_config", fail_on_load)
    with pytest.raises(RuntimeError, match="incomplete load"):
        sampler.activate(c)
    assert sampler.active == b
    assert list(sampler.host_bank) == [b]


def test_offline_cursor_and_warmup():
    from openpi.training.online_static import Constant
    from openpi.training.online_static import Streams
    from openpi.training.online_static import identity

    values = Constant().create()(np.arange(44999, 55001))
    np.testing.assert_array_equal(np.asarray(values), np.full(10002, 2.5e-6, dtype=np.float32))
    streams = Streams(30000)
    first, after = streams.batch(30000)
    assert identity(*first) == "1bead9b0e28ac89dbddef26a5f0ef18992d7356757d8dfe490d31861238fd86e"
    for index in range(30001, 30008):
        streams.batch(index)
    next_states, _ = streams.batch(30008)
    assert identity(*next_states) == after
    replay = Streams(30005)
    for index in range(30005, 30008):
        replay.batch(index)
    restored, _ = replay.batch(30008)
    assert identity(*restored) == after
    with pytest.raises(ValueError, match="reordered"):
        replay.batch(30008)


def test_offline_snapshot_keeps_live_state_unrounded():
    import flax.struct
    import jax
    import jax.numpy as jnp
    import optax

    from openpi.training.online_static import compact_host

    @flax.struct.dataclass
    class State:
        params: jax.Array
        opt_state: tuple
        ema_params: jax.Array

    tx = optax.adamw(learning_rate=2.5e-6)
    x = jnp.linspace(-0.2, 0.8, 1024)
    _, opt = tx.update(jnp.cos(x), tx.init(x), x)
    live = State(x, opt, jnp.sin(x))
    before = online_checkpoint.tree_digest(live)
    stored = compact_host(online_checkpoint.capture(live))
    assert before == online_checkpoint.tree_digest(live)
    assert before != online_checkpoint.tree_digest(stored)
    np.testing.assert_array_equal(live.params, stored.params)
    for name in ("opt_state", "ema_params"):
        orig = getattr(live, name)
        expected = online_checkpoint.as_float(online_checkpoint.as_float(orig, jnp.bfloat16), jnp.float32)
        assert online_checkpoint.tree_digest(getattr(stored, name)) == online_checkpoint.tree_digest(expected)
