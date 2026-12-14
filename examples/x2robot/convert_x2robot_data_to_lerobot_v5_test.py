from fractions import Fraction
import subprocess

import pytest

from convert_x2robot_data_to_lerobot_v5 import probe_video, transcode_video_ffmpeg


def checksums(path):
    result = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-fps_mode", "passthrough",
        "-c:v", "rawvideo", "-threads:v", "1", "-f", "framecrc", "-",
    ], text=True)
    return [line.rsplit(",", 1)[-1].strip() for line in result.splitlines() if not line.startswith("#")]


@pytest.mark.parametrize(("source_fps", "target_fps", "expected"), [
    (25, 12.5, [0, 2, 4, 6, 8]),
    (12.5, 12.5, list(range(9))),
    (25, 20, [0, 1, 2, 4, 5, 6, 8, 8]),
    (25, 30, [0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 8]),
])
def test_transcode_preserves_exact_state_frame_indices(tmp_path, source_fps, target_fps, expected):
    source, target = tmp_path / "source.mp4", tmp_path / "target.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        f"nullsrc=s=32x32:r={source_fps},geq=lum='16+3*N':cb=128:cr=128",
        "-frames:v", "9", "-c:v", "libx264", "-crf", "0", str(source),
    ], check=True)
    assert transcode_video_ffmpeg(str(source), target, (32, 32), target_fps, vcodec="libx264", crf=0) == len(expected)
    assert probe_video(target) == (Fraction(str(target_fps)), len(expected))
    source_hashes = checksums(source)
    assert len(set(source_hashes)) == 9
    assert checksums(target) == [source_hashes[index] for index in expected]
