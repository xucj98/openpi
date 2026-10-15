"""Validate the strict RBD loader against the registered training config."""

from __future__ import annotations

import dataclasses

import numpy as np
import tyro

from openpi.training import config as training_config
from openpi.training import data_loader


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: str
    skip_norm_stats: bool = True


def main(args: Args) -> None:
    config = training_config.get_config(args.config_name)
    loader = data_loader.create_data_loader(
        config,
        framework="pytorch",
        shuffle=False,
        num_batches=1,
        skip_norm_stats=args.skip_norm_stats,
    )
    observation, actions = next(iter(loader))
    action_array = np.asarray(actions)
    expected = (config.batch_size, config.model.action_horizon, config.model.action_dim)
    if action_array.shape != expected:
        raise ValueError(f"RBD batch action shape is {action_array.shape}, expected {expected}")
    if not np.isfinite(action_array).all():
        raise ValueError("RBD batch contains NaN or Inf actions")
    if observation.state.shape[0] != config.batch_size:
        raise ValueError(f"Observation batch size mismatch: {observation.state.shape}")
    print(
        f"Pipeline valid: config={config.name}, actions={action_array.shape}, "
        f"state={observation.state.shape}, skip_norm_stats={args.skip_norm_stats}"
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
