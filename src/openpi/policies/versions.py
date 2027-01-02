"""Run multiple same-architecture EMA checkpoints through one JIT and one accelerator."""

from collections import OrderedDict
import hashlib
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as models
from openpi.shared import array_typing
from openpi.training import checkpoint_metadata


@jax.jit
def normals(words):
    keys = jax.random.wrap_key_data(words, impl="threefry2x32")
    return jax.vmap(lambda key: jax.random.normal(key, (30, 32), dtype=jnp.float32))(keys)


class Versions:
    """The caller verifies the version and owns its read lease throughout inference."""

    def __init__(self, policy, initial, device, *, audit=False):
        self.audit = audit
        self.reference = None
        self.records = {}
        self.tested = set()
        self.last_prediction = None
        self.actual = None
        self.host = jax.devices("cpu")[0]
        self.device = device
        self.policy = policy
        self.initial = Path(initial)
        self.config = checkpoint_metadata.load_train_config(self.initial)
        network = policy._model  # noqa: SLF001 - bind this policy instance to the versioned sampler
        graph, state = nnx.split(network)
        self.graph = graph
        self.shape = [(v.shape, v.dtype) for v in jax.tree.leaves(state)]
        method = type(network).sample_actions

        @jax.jit
        def sample(weights, key, obs, *, noise):
            actions = method(nnx.merge(graph, weights), key, obs, noise=noise, num_steps=10)
            if audit:
                from openpi.training.online_audit import points

                return actions, points(weights)
            return actions

        self.sample = sample
        self.compiled = {}
        self.host_bank = OrderedDict()
        self.host_bank[self.initial] = jax.device_put(state, self.host, may_alias=False)
        jax.block_until_ready(self.host_bank[self.initial])
        self.active = self.initial
        self.weights = state
        # Avoid retaining the initial device state through the NNX module or compiled closure.
        self.policy._sample_actions = self.predict  # noqa: SLF001
        self.policy._model = None  # noqa: SLF001

    def warm(self, batch_size):
        """Compile from the model specification while the simulator starts, without drawing noise."""
        observation, actions = self.config.model.inputs_spec(batch_size=batch_size)
        with array_typing.disable_typechecking():
            self.compiled[batch_size] = self.sample.lower(
                self.weights,
                self.policy._rng,  # noqa: SLF001
                observation,
                noise=actions,
            ).compile()

    def predict(self, key, obs, *, noise):
        method = self.compiled.get(noise.shape[0], self.sample)
        if not self.audit:
            return method(self.weights, key, obs, noise=noise)
        from openpi.training.online_audit import host_points
        from openpi.training.online_audit import point_hash

        active = self.active
        proof = self.records.get(active)
        if proof is None:
            proof = self.records[active] = {"host": host_points(self.host_bank[active])}
        actions, observed = method(self.weights, key, obs, noise=noise)
        device = point_hash(observed)
        if device != proof["host"]:
            raise ValueError("Weights reaching compiled inference differ from the host cache")
        if self.reference is None:
            # The sampler does not donate inputs. Keep an independent copy on their original
            # device, including the typed key, whose PjRT client cannot switch platforms.
            self.reference = jax.tree.map(lambda v: v.copy(), (key, obs, noise))
        changed = self.last_prediction != active
        replay = changed and "action" in proof and active not in self.tested
        action = None
        if "action" not in proof or replay:
            fixed_key, fixed_obs, fixed_noise = self.reference
            replay_method = self.compiled.get(fixed_noise.shape[0], self.sample)
            check, echo = replay_method(self.weights, fixed_key, fixed_obs, noise=fixed_noise)
            action = hashlib.sha256(np.asarray(check).tobytes()).hexdigest()
            if point_hash(echo) != device or proof.setdefault("action", action) != action:
                raise ValueError("A cached version failed fixed-input replay")
            if replay:
                self.tested.add(active)
        self.actual = {"host": proof["host"], "device": device, "action": action, "replay": replay}
        self.last_prediction = active
        return actions

    def activate(self, path):
        path = Path(path)
        if path == self.active:
            return
        if path not in self.host_bank:
            # Free the least recently used host copy before allocating a new one.
            while len(self.host_bank) >= 2:
                self.host_bank.popitem(last=False)
            cfg = checkpoint_metadata.load_train_config(path)
            if cfg.model != self.config.model:
                raise ValueError("Cannot reuse the sampler for a different model")
            with jax.default_device(self.host):
                params = models.restore_params(
                    path / "params", dtype=jnp.bfloat16, sharding=jax.sharding.SingleDeviceSharding(self.host)
                )
                graph, state = nnx.split(cfg.model.load(params))
            if graph != self.graph or [(v.shape, v.dtype) for v in jax.tree.leaves(state)] != self.shape:
                raise ValueError("EMA structure changed")
            self.host_bank[path] = state
        self.host_bank.move_to_end(path)
        if self.device != self.host:
            for value in jax.tree.leaves(self.weights):
                value.delete()
        self.weights = jax.device_put(self.host_bank[path], self.device, may_alias=False)
        self.active = path

    def infer(self, path, observations, keys):
        self.activate(path)
        words = jax.device_put(np.asarray(keys, dtype=np.uint32), self.host)
        noise = np.asarray(normals(words))
        return self.policy.infer_batch(observations, noise=noise), noise
