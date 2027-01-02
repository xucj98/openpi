"""One resident single-node learner. The caller owns rollout, publication and the sample cursor."""

import dataclasses
import functools
import math
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from openpi.models.pi0 import Pi0
from openpi.shared import array_typing
from openpi.training import online_checkpoint as checkpoint
from openpi.training import sharding


def masked_loss(model, key, observation, actions, valid):
    """Normalize within each sample, without leaking any excluded actions into suffix attention."""
    obs, noisy, time, target = Pi0.prepare_loss(key, observation, jnp.where(valid[..., None], actions, 0), train=True)
    noisy = jnp.where(valid[..., None], noisy, target)
    error = model.compute_prepared_loss(obs, noisy, time, target)
    return jnp.mean(jnp.where(valid, error, 0).sum(axis=-1) / valid.sum(axis=-1))


def advance(state, key, batch, *, trainable):
    model = nnx.merge(state.model_def, state.params)
    model.train()
    grad = nnx.value_and_grad(masked_loss, argnums=nnx.DiffState(0, trainable))
    loss, gradients = grad(model, jax.random.fold_in(key, state.step), *sharding.activation_sharding_constraint(batch))
    params = state.params.filter(trainable)
    updates, opt_state = state.tx.update(gradients, state.opt_state, params)
    nnx.update(model, optax.apply_updates(params, updates))
    params = nnx.state(model)
    decay = state.ema_decay
    ema = jax.tree.map(lambda old, new: decay * old + (1 - decay) * new, state.ema_params, params)
    return dataclasses.replace(state, step=state.step + 1, opt_state=opt_state, params=params, ema_params=ema), {
        "loss": loss,
        "grad_norm": optax.global_norm(gradients),
    }


class Learner:
    def __init__(self, inputs, resume=None):
        from jaxlib import xla_client

        self.devices, self.local_batch = checkpoint.training_shape(inputs)
        self.options = xla_client.generate_pjrt_gpu_plugin_options()
        if "online_layout" in inputs and (
            self.options.get("memory_fraction") != 0.98
            or self.options.get("preallocate") is not False
            or self.options["allocator"] != "default"
        ):
            raise ValueError("Unexpected online GPU allocator options")
        if jax.default_backend() != "gpu" or jax.device_count() != self.devices:
            raise ValueError("Training device count differs from signed layout")
        cfg = checkpoint.config(inputs)
        self.static = inputs.get("static", False)
        step_fn = functools.partial(advance, trainable=cfg.trainable_filter)
        if self.static:
            from openpi.training import online_static

            cfg = dataclasses.replace(cfg, lr_schedule=online_static.Constant())
            step_fn = functools.partial(online_static.train, cfg)
        self.mesh, template, self.layouts, self.key = checkpoint.template_for(cfg)
        if resume is None:
            raw, ema = checkpoint.verify_start(inputs)
            self.step = 45000
        else:
            raw = ema = Path(resume["directory"])
            self.step = resume["step"]
        self.state = checkpoint.restore(raw, ema, template, self.layouts, self.step)
        if resume is not None and checkpoint.fingerprint(self.state, self.key) != resume["state"]:
            raise ValueError("Restored training state is not the verified pair")
        replicated = jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec())
        self.layout = jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
        self.key = jax.device_put(self.key, replicated)
        self.advance = jax.jit(
            step_fn,
            in_shardings=(self.layouts, replicated, self.layout),
            out_shardings=(self.layouts, replicated),
            donate_argnums=(0,),
        )
        self.compact = checkpoint.compact_for_training(self.layouts)
        self.cast = jax.jit(lambda x: checkpoint.as_float(x, jnp.bfloat16), out_shardings=self.layouts.ema_params)
        self.compiled = None

    def warm(self, batch):
        """Compile against the real V5 shape. This does not execute the optimizer."""
        data = jax.device_put(batch, self.layout)
        if [s.data.shape[0] for s in data[1].addressable_shards] != [self.local_batch] * self.devices:
            raise ValueError("Physical shard sizes differ from the training layout")
        with sharding.set_mesh(self.mesh), array_typing.disable_typechecking():
            self.compiled = self.advance.lower(self.state, self.key, data).compile()
        usage = self.compiled.memory_analysis()
        return (
            usage.temp_size_in_bytes
            + usage.argument_size_in_bytes
            + usage.output_size_in_bytes
            - usage.alias_size_in_bytes
        )

    def update(self, step, batch):
        if step != self.step + 1 or not batch[2].any(axis=1).all():
            raise ValueError("Nonconsecutive step or empty supervision")
        with sharding.set_mesh(self.mesh):
            self.state, metrics = self.compiled(self.state, self.key, jax.device_put(batch, self.layout))
        values = {k: float(v) for k, v in metrics.items()}
        counts = checkpoint.counts(self.state)
        if not all(map(math.isfinite, values.values())) or counts != (step,) * 3:
            raise ValueError("Invalid loss or optimizer counters")
        self.step = step
        return dict(step=step, counts=counts, **values)

    def snapshot(self, full):
        with array_typing.disable_typechecking():
            if full:
                if not self.static:
                    self.state = self.compact(self.state)
                result = checkpoint.capture(self.state)
            else:
                result = checkpoint.capture(self.cast(self.state.ema_params))
            return result, jax.device_put(self.key, jax.devices("cpu")[0], may_alias=False)
