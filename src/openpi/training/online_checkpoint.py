"""Restore the training state, compact Adam moments and separately served EMA as one pair."""

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from openpi.shared import array_typing
from openpi.training import checkpoint_metadata
from openpi.training import checkpoints
from openpi.training import sharding


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(reference):
    path = Path(reference["path"])
    if checksum(path) != reference["sha256"]:
        raise ValueError(f"Input changed: {path}")
    return path


def inventory(path):
    files = sorted(p for p in path.rglob("*") if p.is_file())
    with ThreadPoolExecutor(4) as executor:
        return {str(p.relative_to(path)): h for p, h in zip(files, executor.map(checksum, files), strict=True)}


def verify_bank(path, reference):
    checks = {}
    for line in checked(reference).read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in checks:
            raise ValueError(f"Duplicate file in inventory: {name}")
        checks[name] = digest
    if inventory(path) != checks:
        raise ValueError(f"Checkpoint disagrees with its source checksums: {path}")
    return checks


def legacy_digest(files):
    h = hashlib.sha256()
    for name in sorted(files, key=Path):
        h.update(name.encode() + b"\0" + bytes.fromhex(files[name]))
    return h.hexdigest()


def verify_start(inputs):
    initial = inputs["start"]
    receipt = json.loads(checked(initial["receipt"]).read_bytes())
    pair = receipt["pair"]
    if (receipt["group"], receipt["step"], pair["count"], receipt["optimizer_count"]) != ("B", 30000, 45000, 45000):
        raise ValueError("Expected the original continuation checkpoint")
    if any(receipt["counts"][k] != 45000 for k in ("step", "opt_state/1/0/count", "opt_state/1/2/count")):
        raise ValueError("Original optimizer counters disagree")
    stage = checked(initial["prefetch"]).parent
    raw = stage / "raw" / str(pair["step"])
    sampler = stage / "sampling" / str(pair["step"])
    ema = Path(initial["ema"])
    if ema != Path(receipt["delivery_path"]) or not Path(initial["ok"]).is_file():
        raise ValueError("Incorrect inference checkpoint or missing publication")
    if json.loads((raw / "pair.json").read_bytes()) != pair:
        raise ValueError("Staged optimizer metadata differs from the source")
    verify_bank(raw, initial["raw_checksums"])
    files = verify_bank(ema, initial["ema_checksums"])
    if files != receipt["manifest"] or legacy_digest(files) != pair["ema_sha256"]:
        raise ValueError("EMA does not belong to this training state")
    if legacy_digest(inventory(sampler)) != pair["sampler_sha256"]:
        raise ValueError("Original sampler changed")
    record = json.loads((sampler / "sampling.json").read_bytes())
    preview = np.load(sampler / "next-batches.npy", allow_pickle=False)
    if (
        record["draws"] != receipt["draws"]
        or record["plan"]["order_sha256"] != receipt["sampler_order_hash"]
        or preview.shape != (8, 96)
        or not np.array_equal(preview[0], record["next_batch"])
    ):
        raise ValueError("Sampler and next batch do not match the initial pair")
    norm = checked(inputs["inference_norm"])
    if norm != ema / "assets" / norm.parent.name / "norm_stats.json":
        raise ValueError("Wrong inference normalization")
    return raw, ema


def training_shape(inputs):
    if "online_layout" not in inputs or inputs["online_layout"] == "4x24":
        return 4, 24
    if inputs["online_layout"] == "2x24":
        return 2, 24
    if inputs["online_layout"] != "2x32":
        raise ValueError("Unsupported training layout")
    return 2, 32


def config(inputs):
    devices, local_batch = training_shape(inputs)
    base = checkpoint_metadata.load_train_config(Path(inputs["model_config_dir"]))
    norm = checked(inputs["norm"])
    if (
        base.seed,
        base.ema_decay,
        base.model.action_horizon,
        base.model.action_dim,
        base.data.mode,
        base.data.state_history_size,
        base.data.state_future_size,
        base.data.state_step,
    ) != (42, 0.99, 30, 32, "sm2sm", 3, 3, 1):
        raise ValueError("Expected the original V5 model and state history")
    if (
        base.data.use_delta_actions
        or base.data.project_from_sm2sm
        or base.data.only_right_obs
        or base.data.mask_left_obs
    ):
        raise ValueError("Unexpected action or observation transform")
    assets = dataclasses.replace(base.data.assets, assets_dir=str(norm.parent.parent), asset_id=norm.parent.name)
    return dataclasses.replace(
        base,
        batch_size=devices * local_batch,
        fsdp_devices=devices,
        gradient_accumulation_steps=1,
        replicate_vision=False,
        async_checkpointing=False,
        wandb_enabled=False,
        resume=True,
        num_train_steps=20000 if inputs.get("long_fifo") else 4000,
        lr_schedule=dataclasses.replace(
            base.lr_schedule, warmup_steps=0, peak_lr=2.5e-6, decay_lr=2.5e-6, decay_steps=4000
        ),
        data=dataclasses.replace(base.data, assets=assets, random_drop_history=0.3, random_drop_future=0.7),
    )


def counts(state):
    return tuple(map(int, (state.step, state.opt_state[1][0].count, state.opt_state[1][2].count)))


def as_float(tree, dtype):
    def cast(x):
        if not jnp.issubdtype(x.dtype, jnp.floating):
            return x
        if isinstance(x, jax.ShapeDtypeStruct):
            return jax.ShapeDtypeStruct(x.shape, dtype, weak_type=x.weak_type)
        return x.astype(dtype)

    return jax.tree.map(cast, tree)


def cast_moments_and_ema(state, dtype):
    """Leave the model parameters and integer counters unchanged."""
    return dataclasses.replace(
        state, opt_state=as_float(state.opt_state, dtype), ema_params=as_float(state.ema_params, dtype)
    )


def compact_for_training(layouts):
    """Materialize the checkpoint precision between separate compiled calls."""
    pack = jax.jit(lambda s: cast_moments_and_ema(s, jnp.bfloat16), out_shardings=layouts, donate_argnums=(0,))
    expand = jax.jit(lambda s: cast_moments_and_ema(s, jnp.float32), out_shardings=layouts, donate_argnums=(0,))

    def compact(state):
        packed = jax.block_until_ready(pack(state))
        return expand(packed)

    return compact


def checked_storage(tree, name):
    """Prove that compact storage preserves every bit of the captured continuation."""
    stored = as_float(tree, jnp.bfloat16)
    for (path, src), dst in zip(jax.tree_util.tree_flatten_with_path(tree)[0], jax.tree.leaves(stored), strict=True):
        if src.dtype == dst.dtype:
            continue
        original = np.asarray(src).reshape(-1)
        packed = np.asarray(dst).reshape(-1)
        block = 1 << 20
        for i in range(0, original.size, block):
            part = original[i : i + block]
            expanded = packed[i : i + block].astype(original.dtype)
            if not np.array_equal(part.view(np.uint8), expanded.view(np.uint8)):
                raise ValueError(f"Lossy checkpoint at {name}{jax.tree_util.keystr(path)} offset {i}")
    return stored


def template_for(cfg):
    from scripts.train import init_train_state

    mesh = sharding.make_mesh(jax.device_count())
    key, init = jax.random.split(jax.random.key(cfg.seed, impl="threefry2x32"))
    state, layouts = init_train_state(cfg, init, mesh, resume=True)
    return mesh, state, layouts, key


def restore(raw, ema, template, layouts, step):
    def request(item, layout):
        args = ocp.checkpoint_utils.construct_restore_args(item, layout)
        return ocp.args.PyTreeRestore(item=item, restore_args=args)

    with array_typing.disable_typechecking(), ocp.PyTreeCheckpointer() as reader:
        train, average = checkpoints._split_params(template)  # noqa: SLF001 - use the same checkpoint partition as offline training
        train_layout, ema_layout = checkpoints._split_params(layouts)  # noqa: SLF001 - use the same checkpoint partition as offline training
        train = dataclasses.replace(train, opt_state=as_float(train.opt_state, jnp.bfloat16))
        state = reader.restore(raw / "train_state", args=request(train, train_layout))
        weights = reader.restore(
            ema / "params", args=request({"params": as_float(average, jnp.bfloat16)}, {"params": ema_layout})
        )
        state = dataclasses.replace(state, opt_state=as_float(state.opt_state, jnp.float32))
        state = checkpoints._merge_params(state, as_float(weights, jnp.float32))  # noqa: SLF001 - use the same checkpoint partition as offline training
    jax.block_until_ready(state)
    if counts(state) != (step,) * 3:
        raise ValueError("Restored state, Adam or LR step does not match the requested cursor")
    for array, expected, layout in zip(
        jax.tree.leaves(state), jax.tree.leaves(template), jax.tree.leaves(layouts), strict=True
    ):
        if (
            array.shape != expected.shape
            or array.dtype != expected.dtype
            or not array.sharding.is_equivalent_to(layout, array.ndim)
        ):
            raise ValueError("Incorrect shape, precision or sharding after readback")
    return state


def tree_digest(tree):
    h = hashlib.sha256()
    for x in jax.tree.leaves(tree):
        h.update(repr((x.shape, str(x.dtype))).encode())
        h.update(np.ascontiguousarray(x).view(np.uint8))
    return h.hexdigest()


def fingerprint(state, key):
    return {
        "raw": tree_digest(state.params),
        "optimizer": tree_digest(state.opt_state),
        "ema": tree_digest(state.ema_params),
        "counts": list(counts(state)),
        "rng": np.asarray(jax.random.key_data(key)).tolist(),
    }


def capture(tree):
    """Own host copies of the physical shards before the next donated update."""
    leaves, layout = jax.tree.flatten(tree)
    parts = []
    for value in leaves:
        if not value.is_fully_addressable:
            raise ValueError("The training pair must be addressable in one process")
        shards = value.addressable_shards
        if value.is_fully_replicated:
            shards = shards[:1]
        for shard in shards:
            shard.data.copy_to_host_async()
        parts.append(shards)
    buffers = []
    for value, shards in zip(leaves, parts, strict=True):
        buffer = np.empty(value.shape, dtype=value.dtype)
        for shard in shards:
            buffer[shard.index] = np.asarray(shard.data)
        buffer.flags.writeable = False
        buffers.append(buffer)
    return jax.tree.unflatten(layout, buffers)


def save(path, inputs, snapshot, key, cursor, *, full, on_ema=None):
    """Write a compact pair or just its inference tree. A separate reader must verify it."""
    import tyro

    path.mkdir(parents=True)
    continuation = None
    if full and inputs.get("long_fifo"):
        from openpi.training.online_audit import pack

        if on_ema is not None:
            raise ValueError("Long runs require the complete continuation before publication")
        detached = snapshot
        snapshot, continuation = pack(path / "precision.bin", snapshot, key)
    metadata = path / "metadata"
    metadata.mkdir()
    norm = checked(inputs["inference_norm"])
    assets = path / "assets"
    target = assets / norm.parent.name / "norm_stats.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(norm.read_bytes())
    cfg = config(inputs)
    data = dataclasses.replace(
        cfg.data, assets=dataclasses.replace(cfg.data.assets, assets_dir=str(assets), asset_id=norm.parent.name)
    )
    (metadata / "train_config.yaml").write_text(tyro.extras.to_yaml(dataclasses.replace(cfg, data=data)))
    (metadata / "datasets.json").write_text(json.dumps({"schema_version": 1, "datasets": cursor["datasets"]}))
    with jax.default_device(jax.devices("cpu")[0]), array_typing.disable_typechecking():
        if full:
            if counts(snapshot) != (cursor["step"],) * 3:
                raise ValueError("Sampler cursor and optimizer step disagree")
            train, average = checkpoints._split_params(snapshot)  # noqa: SLF001 - use the same checkpoint partition as offline training
            train = dataclasses.replace(train, opt_state=checked_storage(train.opt_state, "optimizer"))
        else:
            average = snapshot
        weights = checked_storage(average, "ema") if full else as_float(average, jnp.bfloat16)
        with ocp.Checkpointer(ocp.PyTreeCheckpointHandler(save_concurrent_gb=6)) as writer:
            writer.save(path / "params", args=ocp.args.PyTreeSave(item={"params": weights}))
            if on_ema is not None:
                # All inference files are immutable after this point. Optimizer files have a
                # separate reader and are never required to construct the inference policy.
                early = {
                    "cursor": cursor,
                    "full": False,
                    "state": None,
                    "ema": tree_digest(weights),
                    "training_norm": inputs["norm"]["sha256"],
                    "inference_norm": inputs["inference_norm"]["sha256"],
                }
                (metadata / "online-ema.json").write_text(json.dumps(early, sort_keys=True))
                on_ema(early)
            if full:
                writer.save(path / "train_state", args=ocp.args.PyTreeSave(item=train))
        state = fingerprint(snapshot, key) if full else None
        details = {
            "cursor": cursor,
            "full": full,
            "state": state,
            "ema": tree_digest(weights) if on_ema is None else early["ema"],
            "training_norm": inputs["norm"]["sha256"],
            "inference_norm": inputs["inference_norm"]["sha256"],
        }
    if inputs.get("long_fifo"):
        from openpi.training.online_audit import host_points

        details["sample"] = host_points(weights)
        if full:
            # The asynchronous learner can already be ahead by now. Compare the same frozen step.
            continuation["after_write"] = fingerprint(detached, key)
            if continuation["live"] != continuation["after_write"]:
                raise ValueError("The original host snapshot changed during serialization")
            details["continuation"] = continuation
    (metadata / "online.json").write_text(json.dumps(details, sort_keys=True))
    return details


def inspect(path, inputs, *, ema_only=False):
    """Restore actual tensors from disk on CPU, including the optimizer when present."""
    from openpi.models.model import restore_params

    if jax.default_backend() != "cpu":
        raise ValueError("Readback must run on an independent CPU process")
    descriptor = "online-ema.json" if ema_only else "online.json"
    doc = json.loads((path / "metadata" / descriptor).read_bytes())
    if ema_only and (doc["full"] or doc["state"] is not None):
        raise ValueError("Invalid inference receipt")
    asset = checked(inputs["inference_norm"]).parent.name
    if checksum(path / "assets" / asset / "norm_stats.json") != inputs["inference_norm"]["sha256"] or doc[
        "training_norm"
    ] != checksum(checked(inputs["norm"])):
        raise ValueError("Normalization changed")
    cfg = checkpoint_metadata.load_train_config(path)
    devices, local_batch = training_shape(inputs)
    if (
        cfg.ema_decay != 0.99
        or cfg.batch_size != devices * local_batch
        or cfg.fsdp_devices != devices
        or cfg.gradient_accumulation_steps != 1
        or cfg.data.assets.asset_id != asset
    ):
        raise ValueError("Unexpected configuration on readback")
    weights = restore_params(path / "params", restore_type=np.ndarray)
    if tree_digest(weights) != doc["ema"] or any(
        a.dtype != jnp.bfloat16 or not np.isfinite(a).all() for a in jax.tree.leaves(weights)
    ):
        raise ValueError("Inference weights failed independent readback")
    if inputs.get("long_fifo"):
        from openpi.training.online_audit import host_points

        if host_points(weights) != doc["sample"]:
            raise ValueError("Inference parameter probes disagree")
    del weights
    if doc["full"]:
        _, template, layouts, key = template_for(config(inputs))
        state = restore(path, path, template, layouts, doc["cursor"]["step"])
        if inputs.get("long_fifo"):
            from openpi.training.online_audit import validate

            validate(path, state, key)
        elif fingerprint(state, key) != doc["state"]:
            raise ValueError("Independent model, EMA, optimizer or RNG readback failed")
    return doc
