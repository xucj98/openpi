import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi.training import config as _config
from openpi.training import data_loader
from openpi.training.dataset_sampler import DatasetRatioSampler


def test_exact_quotas_and_coverage_across_permutations():
    # Each loader epoch is only one batch. Sources can be as small as their quota.
    sizes = (49, 24, 29)
    sampler = DatasetRatioSampler(sizes, (0.5, 0.25, 0.25), batch_size=96, seed=7)
    hits = np.zeros(sum(sizes), dtype=int)
    for _ in range(49):
        batch = np.array(list(sampler))
        assert len(batch) == len(sampler) == len(set(batch)) == 96
        sources = np.searchsorted(np.cumsum(sizes), batch, side="right")
        np.testing.assert_array_equal(np.bincount(sources), [48, 24, 24])
        assert np.any(np.diff(sources) < 0)  # Batch positions are shuffled.
        hits[batch] += 1
        for counts in np.split(hits, np.cumsum(sizes)[:-1]):
            assert counts.max() - counts.min() <= 1


@pytest.mark.parametrize(
    ("ratios", "message"),
    [
        ((1.0,), "one dataset_ratios entry per repo_id"),
        ((0.5, 0.4), "sum to 1"),
        ((float("nan"), 0.5), "positive"),
        ((-0.5, 1.5), "positive"),
        ((0.2, 0.8), "Change batch_size or dataset_ratios"),
        ((0.75, 0.25), "has 5 usable samples but needs 6"),
    ],
)
def test_invalid_ratios(ratios, message):
    with pytest.raises(ValueError, match=message):
        DatasetRatioSampler((5, 12), ratios, batch_size=8, seed=0)


@pytest.fixture
def tiny_config(monkeypatch):
    def samples(start, stop):
        return [
            {
                "image": {"cam": np.zeros((1, 1, 3), dtype=np.float32)},
                "image_mask": {"cam": True},
                "state": np.array([i], dtype=np.float32),
                "actions": np.array([[i]], dtype=np.float32),
            }
            for i in range(start, stop)
        ]

    datasets = {"a": samples(0, 5), "b": samples(5, 12), "c": samples(12, 19)}
    meta = SimpleNamespace(tasks={}, fps=10, total_episodes=10)
    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDatasetMetadata", lambda repo_id: meta)
    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDataset", lambda repo_id, **kwargs: datasets[repo_id])
    monkeypatch.setattr(data_loader, "FilteredLeRobotDataset", lambda repo_id, **kwargs: datasets[repo_id])
    return _config.TrainConfig(
        name="mix",
        batch_size=8,
        num_workers=0,
        data=_config.FakeDataConfig(repo_id="a, b, c", dataset_ratios=(0.5, 0.25, 0.25)),
    )


def _batches(config, *, framework="pytorch", shuffle=True, **kwargs):
    loader = data_loader.create_data_loader(
        config, framework=framework, shuffle=shuffle, skip_norm_stats=True, num_batches=8, **kwargs
    )
    return np.stack([np.asarray(actions)[:, 0, 0] for _, actions in loader])


@pytest.mark.parametrize("repo_id", ["a", "a,b, a"])
def test_ratios_require_distinct_sources(tiny_config, repo_id):
    data = dataclasses.replace(tiny_config.data, repo_id=repo_id)
    with pytest.raises(ValueError, match="multiple distinct"):
        _batches(dataclasses.replace(tiny_config, data=data))


def test_jax_and_distributed_pytorch_match_global_batches(tiny_config, monkeypatch):
    expected = _batches(tiny_config, framework="jax")
    np.testing.assert_array_equal(_batches(tiny_config), expected)
    assert not np.array_equal(_batches(dataclasses.replace(tiny_config, seed=17)), expected)
    assert ((expected < 5).sum(axis=1) == 4).all()
    assert ((expected >= 12).sum(axis=1) == 2).all()

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    for rank in range(4):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=rank: rank)
        np.testing.assert_array_equal(_batches(tiny_config), expected[:, rank::4])
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 3)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    with pytest.raises(ValueError, match="divisible by the DDP world size"):
        _batches(tiny_config)


@pytest.mark.parametrize("shuffle", [True, False])
def test_unset_ratios_and_validation_keep_original_order(tiny_config, shuffle):
    # Compare individual indices with the original concatenated loader for four epochs.
    original = torch.utils.data.DataLoader(
        range(19),
        batch_size=8,
        shuffle=shuffle,
        drop_last=True,
        generator=torch.Generator().manual_seed(tiny_config.seed),
    )
    expected = np.stack([batch.numpy() for _ in range(4) for batch in original])
    unset = dataclasses.replace(tiny_config, data=_config.FakeDataConfig(repo_id="a,b,c"))
    np.testing.assert_array_equal(_batches(unset, shuffle=shuffle), expected)
    np.testing.assert_array_equal(_batches(tiny_config, training=False, shuffle=shuffle), expected)
    np.testing.assert_array_equal(_batches(tiny_config, split="val", shuffle=shuffle), expected)
