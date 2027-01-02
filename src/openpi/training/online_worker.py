"""An OpenPI training process with independent CPU data readers and checkpoint verification."""

from concurrent.futures import Future
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import multiprocessing
from multiprocessing.connection import Connection
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def cpu_environment():
    return {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=1"}


def initialize(inputs, cores):
    global transform  # noqa: PLW0603 - process-local transform, initialized once per reader
    os.environ.update(cpu_environment())
    os.sched_setaffinity(0, cores)
    from openpi.training import online_data

    transform = {"online": online_data.pipeline(inputs)}
    if "b30" in inputs:
        transform["b30"] = online_data.pipeline(inputs, original=True)


def decode(request):
    from openpi.training import online_data

    source = request["sample"].get("source")
    if "b30" in transform and source not in ("b30", "old", "fifo"):
        raise ValueError("Unrecognized training stream")
    return online_data.decode(request, transform["b30" if source == "b30" else "online"])


def decode_static(requests, states, expected):
    from openpi.training.online_static import decode_batch

    return decode_batch(requests, states, expected, transform["b30"])


class Readers:
    """Return only the batch whose identities and per-action masks were requested."""

    def __init__(self, stack, inputs, count):
        from openpi.training.online_checkpoint import training_shape

        ranks, local_size = training_shape(inputs)
        self.batch_size = ranks * local_size
        cores = sorted(os.sched_getaffinity(0))
        if not 1 <= count <= len(cores):
            raise ValueError("Reader count exceeds CPU affinity")
        self.pool = stack.enter_context(
            ProcessPoolExecutor(
                count,
                initializer=initialize,
                initargs=(inputs, cores[:count]),
                mp_context=multiprocessing.get_context("spawn"),
            )
        )
        self.pending = {}
        self.static = inputs.get("static", False)
        self.streams = None
        self.rng = {}

    def prepare(self, index, requests):
        if len(requests) != self.batch_size or index in self.pending or len(self.pending) >= (8 if self.static else 3):
            raise ValueError("Invalid or duplicate prefetch request")
        if self.static:
            from openpi.training.online_static import Streams
            from openpi.training.online_static import identity

            cursor = index - 15001
            if self.streams is None:
                self.streams = Streams(cursor)
            states, expected = self.streams.batch(cursor)
            self.rng[index] = {"before": identity(*states), "after": expected, "worker": cursor % 8}
            tasks = self.pool.submit(decode_static, requests, states, expected)
        else:
            tasks = [self.pool.submit(decode, r) for r in requests]
        self.pending[index] = (tasks, [r["sample"] for r in requests])

    def take(self, index):
        from openpi.training.online_data import collate

        tasks, expected = self.pending.pop(index)
        batch, trace = tasks.result() if self.static else collate([task.result() for task in tasks])
        if list(trace) != expected:
            raise ValueError("Reader order changed")
        for row, sample in zip(batch[2], trace, strict=True):
            if sum(int(bit) << t for t, bit in enumerate(row)) != sample["valid"]:
                raise ValueError("Training mask differs from the requested supervision")
        return batch, trace


def check_saved(directory, manifest, details, start, *, early=False):
    from openpi.training import online_checkpoint

    stored = time.time()
    operation = "verify-ema" if early else "verify"
    filename = "readback-ema.json" if early else "readback.json"
    command = [sys.executable, "-Bu", "-m", "openpi.training.online_worker", operation, str(manifest), str(directory)]
    subprocess.run(command, env=os.environ | cpu_environment(), check=True)
    if json.loads((directory / "metadata" / filename).read_bytes()) != details:
        raise ValueError("Independent process did not restore the exact published state")
    if early:
        files = {}
        for name in ("params", "assets"):
            files.update({name + "/" + k: v for k, v in online_checkpoint.inventory(directory / name).items()})
        for name in ("train_config.yaml", "datasets.json", "online-ema.json", filename):
            files["metadata/" + name] = online_checkpoint.checksum(directory / "metadata" / name)
    else:
        files = online_checkpoint.inventory(directory)
    return {
        "directory": str(directory),
        "start": start,
        "saved": stored,
        "verified": time.time(),
        "details": details,
        "files": files,
        "early": early,
    }


def persist(directory, manifest, snapshot, key, cursor, full, preview=None):
    from openpi.training import online_checkpoint

    start = time.time()
    if json.loads(manifest.read_bytes()).get("static"):
        from openpi.training.online_static import compact_host

        snapshot = compact_host(snapshot)
    with ThreadPoolExecutor(1) as readers:

        def begin(details):
            def verify():
                try:
                    preview.set_result(check_saved(directory, manifest, details, start, early=True))
                except Exception as exc:
                    preview.set_exception(exc)

            readers.submit(verify)

        details = online_checkpoint.save(
            directory,
            json.loads(manifest.read_bytes()),
            snapshot,
            key,
            cursor,
            full=full,
            on_ema=begin if preview is not None else None,
        )
    if preview is not None and preview.result()["details"]["ema"] != details["ema"]:
        raise ValueError("Inference and full checkpoint versions differ")
    return check_saved(directory, manifest, details, start)


class Worker:
    def __init__(self, stack, manifest, options):
        from openpi.training.online import Learner

        self.manifest = manifest
        inputs = json.loads(manifest.read_bytes())
        self.readers = Readers(stack, inputs, options["readers"])
        first = (options.get("resume") or {"step": 45000})["step"] + 1 if self.readers.static else 0
        self.readers.prepare(first, options["warm"])
        self.writer = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="checkpoint"))
        self.future = None
        self.learner = Learner(inputs, options.get("resume"))
        batch, trace = self.readers.take(first)
        self.initial = (batch, trace) if self.readers.static else None
        self.peak = self.learner.warm(batch)

    def call(self, msg):
        op = msg["op"]
        if op == "prepare":
            self.readers.prepare(msg["step"], msg["requests"])
            return {}
        if op == "update":
            at = time.time()
            if self.initial is not None:
                batch, trace = self.initial
                self.initial = None
            else:
                batch, trace = self.readers.take(msg["step"])
            begin = time.time()
            result = self.learner.update(msg["step"], batch)
            if self.readers.static:
                result["augmentation"] = self.readers.rng.pop(msg["step"])
            return result | {"samples": trace, "requested": at, "begin": begin, "end": time.time()}
        if op == "snapshot":
            if self.future is not None or msg["cursor"]["step"] != self.learner.step:
                raise ValueError("Unverified writer or wrong step")
            start = time.time()
            frozen, key = self.learner.snapshot(msg["full"])
            self.preview = Future() if msg.get("preview") and msg["full"] else None
            self.future = self.writer.submit(
                persist,
                Path(msg["directory"]),
                self.manifest,
                frozen,
                key,
                msg["cursor"],
                msg["full"],
                self.preview,
            )
            return {"step": self.learner.step, "start": start, "frozen": time.time()}
        if op == "receipt":
            if self.future is None:
                raise ValueError("No outstanding publication")
            preview = None
            if self.preview is not None and self.preview.done():
                preview = self.preview.result()
                self.preview = None
            if not msg["wait"] and not self.future.done():
                return {"receipt": None, "preview": preview}
            result = self.future.result()
            self.future = None
            if self.preview is not None:
                preview = self.preview.result()
                self.preview = None
            return {"receipt": result, "preview": preview}
        raise ValueError(f"Unsupported training request {op}")


def serve(manifest, fd):
    with Connection(fd) as pipe, ExitStack() as stack:
        try:
            hello = json.loads(pipe.recv_bytes())
            if hashlib.sha256(manifest.read_bytes()).hexdigest() != hello["manifest"]:
                raise ValueError("Initial data changed")
            worker = Worker(stack, manifest, hello)
            pipe.send_bytes(
                json.dumps(
                    {
                        "step": worker.learner.step,
                        "memory_bytes": worker.peak,
                        "devices": worker.learner.devices,
                        "local_batch": worker.learner.local_batch,
                        "xla": worker.learner.options,
                    }
                ).encode()
            )
            while True:
                msg = json.loads(pipe.recv_bytes())
                if msg["op"] == "close":
                    if worker.future is not None:
                        raise ValueError("Unacknowledged checkpoint")
                    pipe.send_bytes(b"{}")
                    return
                pipe.send_bytes(json.dumps(worker.call(msg), allow_nan=False).encode())
        except Exception:
            pipe.send_bytes(json.dumps({"error": traceback.format_exc()}).encode())
            raise


if __name__ == "__main__":
    operation, source, value = sys.argv[1:]
    if operation in ("verify", "verify-ema"):
        from openpi.training.online_checkpoint import inspect

        model = Path(value)
        result = inspect(model, json.loads(Path(source).read_bytes()), ema_only=operation == "verify-ema")
        filename = "readback-ema.json" if operation == "verify-ema" else "readback.json"
        with (model / "metadata" / filename).open("x") as out:
            json.dump(result, out, sort_keys=True)
            out.flush()
            os.fsync(out.fileno())
    elif operation == "serve":
        serve(Path(source), int(value))
    else:
        raise SystemExit("Expected serve or verify")
