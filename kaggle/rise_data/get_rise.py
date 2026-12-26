"""Download the RISE clips (CC0), verify them and keep them as this Kaggle kernel's output."""

import collections
import hashlib
import json
import os
import subprocess
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

CLIPS_URL = "https://ndownloader.figshare.com/files/63017020"
CLIPS_MD5 = "a28b6fea8bf056cce67c8306620549b3"
METADATA_URL = (
    "https://raw.githubusercontent.com/CMU-CREATE-Lab/deep-smoke-machine/master/"
    "back-end/data/dataset/2020-02-24/metadata_02242020.json"
)
OUT = Path("/kaggle/working")
UNPACKED = Path("/tmp/rise")


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as file:
        while block := file.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def probe(path):
    """Name, number of frames and frame size of a clip."""
    video, count, shape = cv2.VideoCapture(str(path)), 0, None
    while True:
        ok, frame = video.read()
        if not ok:
            return path.stem, count, str(shape)
        shape = frame.shape
        count += 1


def main():
    archive = OUT / "videos.tar.gz"
    subprocess.run(["wget", "-q", "--tries=5", "-c", "-O", str(archive), CLIPS_URL], check=True)
    assert md5(archive) == CLIPS_MD5, "the download is damaged"
    metadata = OUT / "metadata.json"
    subprocess.run(["wget", "-q", "-O", str(metadata), METADATA_URL], check=True)

    UNPACKED.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(UNPACKED, filter="data")
    paths = sorted(p for p in UNPACKED.rglob("*.mp4") if not p.name.startswith("._"))
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        clips = list(pool.map(probe, paths, chunksize=64))

    labelled = {clip["file_name"] for clip in json.loads(metadata.read_text())}
    names = {name for name, _, _ in clips}
    report = {
        "clips": len(clips),
        "labels": len(labelled),
        "labels_without_clip": len(labelled - names),
        "clips_without_label": len(names - labelled),
        "frame_counts": dict(collections.Counter(count for _, count, _ in clips)),
        "shapes": dict(collections.Counter(shape for _, _, shape in clips)),
        "unreadable": [name for name, count, _ in clips if count == 0],
    }
    (OUT / "check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
