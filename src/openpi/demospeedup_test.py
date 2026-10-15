import json

import numpy as np
import pytest

import openpi.demospeedup as demospeedup


def test_kde_entropy_separates_identical_and_spread_samples() -> None:
    identical = np.zeros((20, 3), dtype=np.float32)
    spread = np.stack([np.arange(20), np.arange(20) * 2, np.arange(20) * -3], axis=1).astype(np.float32)
    assert demospeedup.gaussian_kde_entropy(identical) < demospeedup.gaussian_kde_entropy(spread)


def test_entropy_clustering_returns_complete_binary_labels() -> None:
    entropy = np.concatenate(
        [np.linspace(0.1, 0.3, 20), np.linspace(3.0, 3.4, 20), np.linspace(0.2, 0.4, 20)]
    )
    result = demospeedup.cluster_precision_labels(entropy, min_cluster_size=5)
    assert result["labels"].shape == entropy.shape
    assert set(np.unique(result["labels"])) <= {demospeedup.PRECISION_LABEL, demospeedup.CASUAL_LABEL}
    assert np.any(result["labels"] == demospeedup.PRECISION_LABEL)
    assert np.any(result["labels"] == demospeedup.CASUAL_LABEL)


def test_integer_indices_for_uniform_labels() -> None:
    assert demospeedup.select_action_indices(np.zeros(40), 10).tolist() == list(range(1, 20, 2))
    assert demospeedup.select_action_indices(np.ones(40), 10).tolist() == list(range(3, 40, 4))


def test_mixed_labels_do_not_jump_over_precision_boundary() -> None:
    labels = np.ones(40, dtype=np.int8)
    labels[2:8] = demospeedup.PRECISION_LABEL
    indices = demospeedup.select_action_indices(labels, 5)
    assert indices.tolist() == [1, 3, 5, 7, 11]


def test_transform_selects_matching_padding() -> None:
    actions = np.arange(40 * 2).reshape(40, 2)
    pad = np.zeros(40, dtype=bool)
    pad[18:] = True
    result = demospeedup.DemoSpeedupInputs(action_horizon=10)(
        {"actions": actions, "actions_is_pad": pad, "_demospeedup_labels": np.zeros(40)}
    )
    expected = np.arange(1, 20, 2)
    np.testing.assert_array_equal(result["actions"], actions[expected])
    np.testing.assert_array_equal(result["actions_is_pad"], pad[expected])
    assert result["actions"].shape == (10, 2)


@pytest.mark.parametrize(("precision_rate", "casual_rate"), [(0, 4), (2, 0), (4, 2), (2.5, 4)])
def test_invalid_rates_fail(precision_rate, casual_rate) -> None:
    with pytest.raises(ValueError, match="rate"):
        demospeedup.validate_rates(precision_rate, casual_rate)


class _FakeDataset:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def _write_manifest(tmp_path, *, label_length=4, include_label=True) -> None:
    manifest = {
        "schema_version": demospeedup.MANIFEST_SCHEMA_VERSION,
        "repo_id": "test_repo",
        "episodes": [
            {
                "episode_index": 0,
                "raw_episode_name": "episode_zero",
                "lerobot_frame_count": 4,
                "label_file": "episodes/episode_000000.json",
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    if include_label:
        label_path = tmp_path / "episodes" / "episode_000000.json"
        label_path.parent.mkdir()
        label_path.write_text(
            json.dumps(
                {
                    "schema_version": demospeedup.LABEL_SCHEMA_VERSION,
                    "episode_index": 0,
                    "raw_episode_name": "episode_zero",
                    "episode_length": 4,
                    "labels": [0] * label_length,
                }
            )
        )


def test_dataset_preserves_observation_count_and_pads_label_window(tmp_path) -> None:
    _write_manifest(tmp_path)
    source = _FakeDataset([{"episode_index": 0, "frame_index": index} for index in range(4)])
    wrapped = demospeedup.DemoSpeedupDataset(
        source,
        tmp_path,
        action_horizon=2,
        precision_rate=2,
        casual_rate=4,
        expected_repo_id="test_repo",
    )
    assert len(wrapped) == len(source)
    assert wrapped[3]["_demospeedup_labels"].shape == (8,)
    assert np.all(wrapped[3]["_demospeedup_labels"] == demospeedup.PRECISION_LABEL)


@pytest.mark.parametrize(("label_length", "include_label"), [(3, True), (4, False)])
def test_dataset_fails_on_missing_or_misaligned_labels(tmp_path, label_length, include_label) -> None:
    _write_manifest(tmp_path, label_length=label_length, include_label=include_label)
    source = _FakeDataset([{"episode_index": 0, "frame_index": index} for index in range(4)])
    with pytest.raises((ValueError, FileNotFoundError)):
        demospeedup.DemoSpeedupDataset(source, tmp_path, action_horizon=2, expected_repo_id="test_repo")


def test_dataset_fails_on_raw_episode_name_mismatch(tmp_path) -> None:
    _write_manifest(tmp_path)
    label_path = tmp_path / "episodes" / "episode_000000.json"
    body = json.loads(label_path.read_text())
    body["raw_episode_name"] = "wrong_episode"
    label_path.write_text(json.dumps(body))
    source = _FakeDataset([{"episode_index": 0, "frame_index": index} for index in range(4)])

    with pytest.raises(ValueError, match="Raw episode name mismatch"):
        demospeedup.DemoSpeedupDataset(source, tmp_path, action_horizon=2, expected_repo_id="test_repo")
