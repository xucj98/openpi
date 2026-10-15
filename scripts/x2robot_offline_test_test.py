import json

import numpy as np
import pytest

from scripts import x2robot_offline_test as offline


def test_demospeedup_target_offsets() -> None:
    precision = offline.demospeedup_target_offsets(np.zeros(40), 10, 2, 4)
    casual = offline.demospeedup_target_offsets(np.ones(40), 10, 2, 4)
    assert precision.tolist() == list(range(2, 21, 2))
    assert casual.tolist() == list(range(4, 41, 4))


def test_offline_metrics_include_smoothness_and_range() -> None:
    pred = np.arange(5 * 14, dtype=np.float32).reshape(5, 14) / 100
    gt = pred.copy()
    metrics = offline.compute_metrics(
        pred,
        gt,
        None,
        action_q01=np.zeros(14),
        action_q99=np.full(14, 0.5),
        inference_times_ms=np.asarray([10.0, 20.0]),
    )
    assert metrics["robot_mae"] == 0.0
    assert metrics["delta_abs_p95"] > 0.0
    assert metrics["outside_training_q01_q99_fraction"] > 0.0
    assert metrics["inference_ms_mean"] == 15.0


def test_offline_metrics_reject_nonfinite_predictions() -> None:
    pred = np.zeros((2, 14), dtype=np.float32)
    pred[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        offline.compute_metrics(pred, np.zeros_like(pred), None)


def test_load_demospeedup_labels_rejects_raw_name_mismatch(tmp_path) -> None:
    (tmp_path / "episodes").mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "repo_id": "test_repo",
                "episodes": [
                    {
                        "episode_index": 0,
                        "raw_episode_name": "episode_zero",
                        "lerobot_frame_count": 2,
                        "label_file": "episodes/episode_000000.json",
                    }
                ],
            }
        )
    )
    (tmp_path / "episodes" / "episode_000000.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "episode_index": 0,
                "raw_episode_name": "wrong_episode",
                "episode_length": 2,
                "labels": [0, 1],
            }
        )
    )

    with pytest.raises(ValueError, match="Raw episode name mismatch"):
        offline.load_demospeedup_labels(tmp_path)
