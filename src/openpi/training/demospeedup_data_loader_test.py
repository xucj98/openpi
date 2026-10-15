import json

import numpy as np

import openpi.demospeedup as demospeedup
from openpi.training import config
from openpi.training import data_loader


class _FakeDataset:
    def __init__(self, count: int = 32):
        self._samples = [
            {
                "episode_index": 0,
                "frame_index": 0,
                "actions": np.arange(40 * 32, dtype=np.float32).reshape(40, 32),
                "actions_is_pad": np.zeros(40, dtype=bool),
            }
            for _ in range(count)
        ]

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, index):
        return dict(self._samples[index])


def _write_labels(root) -> None:
    (root / "episodes").mkdir()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": demospeedup.MANIFEST_SCHEMA_VERSION,
                "repo_id": "test_repo",
                "episodes": [
                    {
                        "episode_index": 0,
                        "raw_episode_name": "episode_zero",
                        "lerobot_frame_count": 1,
                        "label_file": "episodes/episode_000000.json",
                    }
                ],
            }
        )
    )
    (root / "episodes" / "episode_000000.json").write_text(
        json.dumps(
            {
                "schema_version": demospeedup.LABEL_SCHEMA_VERSION,
                "episode_index": 0,
                "raw_episode_name": "episode_zero",
                "episode_length": 1,
                "labels": [demospeedup.CASUAL_LABEL],
            }
        )
    )


def test_shared_dataset_builder_expands_then_rbd_selects_batch(monkeypatch, tmp_path) -> None:
    _write_labels(tmp_path)
    requested_horizons = []

    def fake_create_torch_dataset(data_config, action_horizon, model_config, **kwargs):
        del data_config, model_config, kwargs
        requested_horizons.append(action_horizon)
        return _FakeDataset()

    monkeypatch.setattr(data_loader, "create_torch_dataset", fake_create_torch_dataset)
    data_config = config.DataConfig(
        repo_id="test_repo",
        demospeedup=config.DemoSpeedupConfig(
            label_root=str(tmp_path), precision_rate=2, casual_rate=4, strict=True
        ),
    )
    dataset = data_loader.create_torch_dataset_with_speedup(data_config, 10, model_config=object())
    assert requested_horizons == [40]
    assert len(dataset) == 32

    transform = demospeedup.DemoSpeedupInputs(action_horizon=10, precision_rate=2, casual_rate=4)
    batch = np.stack([transform(dataset[index])["actions"] for index in range(32)])
    assert batch.shape == (32, 10, 32)
    expected_indices = np.arange(3, 40, 4)
    np.testing.assert_array_equal(batch[0], _FakeDataset(1)[0]["actions"][expected_indices])
