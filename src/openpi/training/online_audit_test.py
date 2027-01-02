"""Detached writes, continuation on disk, and the actual compiled version switch."""

from types import SimpleNamespace

from flax import nnx
import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.policies import versions
from openpi.training import online_audit as audit
from openpi.training import online_checkpoint as ck
from openpi.training import optimizer


@flax.struct.dataclass
class Tiny:
    step: object
    params: object
    opt_state: object
    ema_params: object


def test_exact_two_steps_with_detached_write_and_recovery(tmp_path):
    tx = optimizer.create_optimizer(optimizer.AdamW(), optimizer.CosineDecaySchedule(0, 2.5e-6, 20000, 2.5e-6))
    params = {"kernel": jnp.linspace(-1.5, 2, 4096)}
    initial = Tiny(jnp.int32(0), params, tx.init(params), params)

    def update(state):
        import optax

        delta, opt = tx.update(jax.tree.map(jnp.sin, state.params), state.opt_state, state.params)
        new = optax.apply_updates(state.params, delta)
        return Tiny(state.step + 1, new, opt, jax.tree.map(lambda x, y: 0.99 * x + 0.01 * y, state.ema_params, new))

    key = jax.random.key(42)
    live = update(update(initial))
    continuous = ck.fingerprint(update(update(live)), key)
    before = audit.live(live)
    shadow = ck.capture(live)
    assert audit.host(shadow) == before
    packed, proof = audit.pack(tmp_path / "precision.bin", shadow, key)
    assert proof["live"] == ck.fingerprint(live, key)
    assert proof["difference"]["adam"]["changed"] > 0
    assert proof["difference"]["ema"]["changed"] > 0
    assert audit.live(live) == before
    assert ck.fingerprint(update(update(live)), key) == continuous
    restored = audit.expand(tmp_path / "precision.bin", jax.device_put(packed))
    assert ck.fingerprint(restored, key) == proof["live"]
    assert ck.fingerprint(update(update(restored)), key) == continuous
    with (tmp_path / "precision.bin").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="Trailing"):
        audit.expand(tmp_path / "precision.bin", jax.device_put(packed))


class Network(nnx.Module):
    def __init__(self, weight):
        self.layer = nnx.Param(jnp.full((3, 4), weight, dtype=jnp.bfloat16))

    def sample_actions(self, key, obs, *, noise, num_steps):
        return obs + jnp.mean(self.layer.value.astype(jnp.float32)) + noise


@pytest.mark.parametrize("index", [0, 1])
def test_compiled_version_switch_a_b_a(tmp_path, monkeypatch, index):
    devices = jax.devices("cpu")
    if len(devices) <= index:
        pytest.skip("Set XLA_FLAGS=--xla_force_host_platform_device_count=2")
    device = devices[index]
    cfg = SimpleNamespace(model=SimpleNamespace(load=lambda x: Network(x)))
    monkeypatch.setattr(versions.checkpoint_metadata, "load_train_config", lambda _: cfg)
    monkeypatch.setattr(versions.models, "restore_params", lambda *a, **k: 2.0)
    with jax.default_device(device):
        p = SimpleNamespace(_model=Network(1.0), _rng=jax.random.key(0))
    system = versions.Versions(p, tmp_path / "a", device, audit=True)
    obs = jax.device_put(jnp.ones((5, 4)), device)

    def call():
        return system.predict(jax.device_put(jax.random.key(0), device), obs, noise=jnp.zeros_like(obs))

    with jax.default_device(device):
        example = jax.ShapeDtypeStruct((50, 4), jnp.float32)
        system.compiled[50] = system.sample.lower(system.weights, jax.random.key(0), example, noise=example).compile()
    a = call()
    first = system.actual.copy()
    fixed_key, fixed_obs, fixed_noise = system.reference
    assert jax.dtypes.issubdtype(fixed_key.dtype, jax.dtypes.prng_key)
    assert fixed_key.device == fixed_obs.device == fixed_noise.device == device
    assert fixed_obs is not obs
    assert fixed_obs.unsafe_buffer_pointer() != obs.unsafe_buffer_pointer()
    system.activate(tmp_path / "b")
    full = jax.device_put(jnp.ones((50, 4)), device)
    b = system.predict(jax.device_put(jax.random.key(0), device), full, noise=jnp.zeros_like(full))[:5]
    assert system.actual["device"] != first["device"]
    assert system.actual["action"] != first["action"]
    assert np.all(np.asarray(b) != np.asarray(a))
    system.activate(tmp_path / "a")
    np.testing.assert_array_equal(call(), a)
    assert system.actual["action"] == first["action"]
    assert system.actual["replay"]
    system.weights = jax.device_put(system.host_bank[tmp_path / "b"], device)
    with pytest.raises(ValueError, match="compiled inference"):
        call()


def test_distributed_snapshot_probes_match_cpu_reassembly():
    devices = jax.devices("cpu")
    if len(devices) < 2:
        pytest.skip("Set XLA_FLAGS=--xla_force_host_platform_device_count=2")
    mesh = jax.sharding.Mesh(np.asarray(devices[:2]), ("fsdp",))
    tree = {}
    for i, axes in enumerate((("fsdp", None), (None, "fsdp"), (None, None))):
        layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*axes))
        tree[str(i)] = jax.device_put(np.arange(48 * 56, dtype=np.float32).reshape(48, 56), layout)
    tree["step"] = jnp.int32(45000)
    for arrays, offsets, _ in audit.routes(jax.tree.leaves(tree)):
        assert len({x.device for x in arrays}) == 1
        assert " all-gather(" not in audit.local_points.lower(arrays, offsets).compile().as_text()
    probes = audit.point_hash(audit.sample(tree))
    assert probes == audit.host_points(ck.capture(tree))
