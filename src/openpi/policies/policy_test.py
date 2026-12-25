import flax.nnx as nnx
import jax
import numpy as np
from openpi_client import action_chunk_broker
import pytest

from openpi.policies import aloha_policy
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config


class _Sampler(nnx.Module):
    def sample_actions(self, rng, observation, *, noise=None):
        if noise is None:
            noise = jax.random.normal(rng, (observation.state.shape[0], 3, 4))
        return noise + observation.state[:, None, :]


def test_infer_batch():
    def inputs(obs):
        return {"image": {}, "image_mask": {}, "state": obs.pop("position") * 2}

    def outputs(data):
        return {"actions": (data["actions"] + data["state"])[:, :2]}

    policy = _policy.Policy(_Sampler(), rng=jax.random.key(42), transforms=[inputs], output_transforms=[outputs])
    rng = np.random.default_rng(0)
    observations = [{"position": rng.normal(size=4).astype(np.float32)} for _ in range(3)]
    noise = rng.normal(size=(3, 3, 4)).astype(np.float32)
    batch = policy.infer_batch(observations, noise=noise)
    assert batch.shape == (3, 3, 2)
    assert batch.dtype == np.float32
    for i, observation in enumerate(observations):
        np.testing.assert_allclose(batch[i], policy.infer(observation, noise=noise[i])["actions"], atol=1e-6)

    other = _policy.Policy(_Sampler(), rng=jax.random.key(42), transforms=[inputs], output_transforms=[outputs])
    assert not np.array_equal(other.infer_batch(observations), other.infer_batch(observations))


@pytest.mark.manual
def test_infer():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    example = aloha_policy.make_aloha_example()
    result = policy.infer(example)

    assert result["actions"].shape == (config.model.action_horizon, 14)


@pytest.mark.manual
def test_broker():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    broker = action_chunk_broker.ActionChunkBroker(
        policy,
        # Only execute the first half of the chunk.
        action_horizon=config.model.action_horizon // 2,
    )

    example = aloha_policy.make_aloha_example()
    for _ in range(config.model.action_horizon):
        outputs = broker.infer(example)
        assert outputs["actions"].shape == (14,)
