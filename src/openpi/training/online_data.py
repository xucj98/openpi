"""Read explicit simulation samples supplied by the caller. All frames are at 12.5 Hz."""

import dataclasses
from functools import lru_cache
from pathlib import Path
import random

import av
import numpy as np

from examples.x2robot.convert_x2robot_data_to_lerobot_v5 import FILE_CAMERA_MAPPING
from examples.x2robot.convert_x2robot_data_to_lerobot_v5 import load_json_data
from openpi import transforms
from openpi.models.model import Observation
from openpi.training.online_checkpoint import checksum
from openpi.training.online_checkpoint import config


@lru_cache(maxsize=32768)
def _verify(path, expected, inode, size, modified):
    if checksum(path) != expected:
        raise ValueError(f"Changed episode artifact: {path}")


def _rgb(path, index, frames):
    with av.open(str(path)) as clip:
        video = clip.streams.video[0]
        video.codec_context.thread_count = 1
        if video.frames != frames or float(video.average_rate) != 12.5:
            raise ValueError(f"Unexpected video clock or length: {path}")
        pts = (video.start_time or 0) + round(index / (12.5 * video.time_base))
        clip.seek(pts, stream=video, backward=True)
        for frame in clip.decode(video):
            if frame.pts == pts:
                return frame.to_ndarray(format="rgb24")
            if frame.pts > pts:
                break
    raise ValueError(f"Missing frame {index} in {path}")


def window(request, *, images=True):
    folder = Path(request["directory"])
    frames = request["frames"]
    sample = request["sample"]
    center, stop = sample["center"], sample["stop"]
    if not 0 <= center < stop < frames:
        raise ValueError("Action row outside its labeled operation")
    for name, expected in request["checksums"].items():
        path = folder / name
        st = path.stat()
        _verify(path, expected, st.st_ino, st.st_size, st.st_mtime_ns)
    state, commands, fps, count = load_json_data(str(folder), frames, 12.5)
    if (fps, count, state.shape, commands.shape) != (12.5, frames, (frames, 28), (frames, 28)):
        raise ValueError(f"V5 controls have the wrong dimensions in {folder}")
    offsets = center + np.arange(-3, 4)
    states = transforms.pad_to_dim(state[np.clip(offsets, 0, stop - 1)], 32)
    states[:, -1] = offsets >= stop
    ticks = np.arange(30)
    n = min(stop - center, 30)
    actions = np.zeros((30, 28), dtype=commands.dtype)
    actions[:n] = commands[center + 1 : center + 1 + n]
    bits = sample["valid"]
    if sample.get("source") == "b30":
        # Original LeRobot V5 clamps both windows at episode boundaries, and
        # optimizes every action position. Only the admissible centers are trimmed.
        if stop != frames - 1 or bits != (1 << 30) - 1:
            raise ValueError("B30 requires the complete episode window")
        states = state[np.clip(offsets, 0, stop - 1)]
        actions = commands[np.minimum(center + ticks + 1, stop)]
    elif not 0 < bits < 1 << n:
        raise ValueError("Mask is empty or extends beyond the current operation")
    valid = ((bits >> ticks) & 1).astype(np.bool_)
    if not np.isfinite(states).all() or not np.isfinite(actions[valid]).all():
        raise ValueError("Nonfinite observation or target")
    item = {"state": states, "actions": actions, "actions_is_pad": ticks >= n, "task": sample["instruction"]}
    if images:
        item.update({key: _rgb(folder / name, center, frames) for key, name in FILE_CAMERA_MAPPING.items()})
    return item, valid


def pipeline(inputs, *, original=False):
    cfg = config(inputs)
    if original:
        if "b30" not in inputs:
            raise ValueError("Missing B30 manifests")
        cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, random_drop_future=0.3))
    data = cfg.data.create_for_training(cfg.assets_dirs, cfg.model)
    return transforms.compose(
        [
            *data.repack_transforms.inputs,
            *data.data_transforms.inputs,
            transforms.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
            *data.model_transforms.inputs,
        ]
    )


def decode(request, transform):
    raw, mask = window(request)
    sample = request["sample"]
    seed = sample["seed"]
    # An isolated reader executes transforms sequentially, preserving both RNG streams.
    py, np_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed([seed & 0xFFFFFFFF, seed >> 32])
        result = transform(raw)
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
    return result, mask, sample


def collate(items):
    values, valid, trace = zip(*items, strict=True)
    batch = {
        key: np.stack([row[key] for row in values]) for key in ("state", "tokenized_prompt", "tokenized_prompt_mask")
    }
    for key in ("image", "image_mask"):
        batch[key] = {cam: np.stack([row[key][cam] for row in values]) for cam in values[0][key]}
    batch["state"] = batch["state"].astype(np.float32, copy=False)
    actions = np.stack([row["actions"] for row in values]).astype(np.float32, copy=False)
    return (Observation.from_dict(batch), actions, np.stack(valid)), trace
