"""Recreate the original LeRobot V5 videos on job-private scratch, without staging weights."""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from examples.x2robot import convert_x2robot_data_to_lerobot_v5 as v5
from openpi.training.online_checkpoint import checksum


def prepare(directory, source):
    item = Path(source["directory"])
    dest = directory / source["uid"] / item.name
    if dest.parent.parent != directory or dest.resolve() != dest:
        raise ValueError("Unexpected episode path")
    dest.mkdir(parents=True)
    files = {}
    n = source["frames"]
    for name, expected in source["checksums"].items():
        if Path(name).name != name or checksum(item / name) != expected:
            raise ValueError(f"Changed original B30 media in {item}")
        target = dest / name
        if name.endswith(".json"):
            shutil.copyfile(item / name, target)
        else:
            if name not in v5.FILE_CAMERA_MAPPING.values() or v5.probe_video(item / name) != (Fraction(25, 2), n):
                raise ValueError(f"Unexpected 12.5 Hz clip in {item}")
            v5.transcode_video_ffmpeg(
                str(item / name),
                target,
                (320, 240),
                12.5,
                "libx264",
                "yuv420p",
                2,
                23,
                source_indices=np.arange(n),
                single_thread=True,
            )
        files[name] = checksum(target)
    return source["uid"], files


def main(spec, destination, output):
    directory = Path(destination).resolve()
    directory.mkdir()
    episodes = json.loads(Path(spec).read_bytes())
    records = {}
    with ThreadPoolExecutor(min(24, len(os.sched_getaffinity(0)))) as pool:
        for uid, files in pool.map(lambda episode: prepare(directory, episode), episodes):
            if uid in records:
                raise ValueError("Duplicate cached episode")
            records[uid] = files
            if len(records) % 100 == 0:
                print("V5 clips complete", len(records), len(episodes), flush=True)
    with Path(output).open("x") as stream:
        json.dump(records, stream, sort_keys=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
