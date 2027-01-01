"""Tests for online batches, supervision traces, and checkpoint layout selection."""

from concurrent.futures import Future

import numpy as np
import pytest

from openpi.training import online_checkpoint
from openpi.training import online_data
from openpi.training import online_worker


@pytest.mark.parametrize(
    ("layout", "expected"), [(None, (4, 24)), ("2x32", (2, 32)), ("2x24", (2, 24)), ("4x24", (4, 24))]
)
def test_training_shape(layout, expected):
    assert online_checkpoint.training_shape({} if layout is None else {"online_layout": layout}) == expected


def test_invalid_shape():
    with pytest.raises(ValueError, match="layout"):
        online_checkpoint.training_shape({"online_layout": "other"})


def test_batch_trace_and_bit_order(monkeypatch):
    samples = [{"uid": "first", "valid": 5}, {"uid": "second", "valid": 2}]
    mask = np.array([[True, False, True], [False, True, False]])
    readers = online_worker.Readers.__new__(online_worker.Readers)
    readers.batch_size = 2
    readers.pending = {}
    with pytest.raises(ValueError, match="prefetch"):
        readers.prepare(1, [])
    tasks = [Future(), Future()]
    for task, sample in zip(tasks, samples, strict=True):
        task.set_result(sample)
    monkeypatch.setattr(online_data, "collate", lambda rows: ((None, None, mask), rows))
    readers.pending[1] = (tasks, samples)
    assert readers.take(1)[1] == samples
    readers.pending[2] = (tasks, samples[::-1])
    with pytest.raises(ValueError, match="order"):
        readers.take(2)
    mask[0, 1] = True
    readers.pending[3] = (tasks, samples)
    with pytest.raises(ValueError, match="mask"):
        readers.take(3)
