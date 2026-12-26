"""Collect the smokiest clip of every view, day and hour for the dashboard. Runs on Kaggle.

Writes evidence.tar (one mp4 and one still per clip) and evidence.csv.
"""

import collections
import csv
import glob
import io
import os
import subprocess
import tarfile
from pathlib import Path

import cv2

OUT = Path(os.environ.get("SMOKE_OUT", "/kaggle/working"))
CLIPS = Path(os.environ.get("SMOKE_CLIPS", "/tmp/rise"))
SCORES = os.environ.get("SMOKE_SCORES", "/kaggle/input")


def load_scores():
    """Mean score per clip, as the other plants were scored by several models."""
    values = collections.defaultdict(list)
    for path in glob.glob(f"{SCORES}/**/days_s*.csv", recursive=True):
        with open(path) as file:
            for row in csv.DictReader(file):
                values[row["name"]].append(float(row["p"]))
    return {name: sum(v) / len(v) for name, v in values.items()}


def smokiest_per_hour(scores):
    best = {}
    for name, p in scores.items():
        parts = name.split("-")
        key = ("-".join(parts[:2]), "-".join(parts[2:5]), int(parts[-2]) // 3600)
        if key not in best or p > best[key][1]:
            best[key] = (name, p)
    return best


def still_image(path):
    """Middle frame as an enlarged JPEG, or None if the clip cannot be read."""
    video, frames = cv2.VideoCapture(path), []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(frame)
    if not frames:
        return None
    image = cv2.resize(frames[len(frames) // 2], (360, 360), interpolation=cv2.INTER_CUBIC)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def add_file(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def main():
    best = smokiest_per_hour(load_scores())
    if not CLIPS.exists():
        CLIPS.mkdir(parents=True)
        archive = glob.glob("/kaggle/input/**/videos.tar.gz", recursive=True)[0]
        subprocess.run(["tar", "-xzf", archive, "-C", str(CLIPS)], check=True)
    found = glob.glob(str(CLIPS / "**/*.mp4"), recursive=True)
    paths = {Path(p).stem: p for p in found if not Path(p).name.startswith("._")}

    rows, missing = [], 0
    with tarfile.open(OUT / "evidence.tar", "w") as tar:
        for (view, day, _), (name, p) in sorted(best.items()):
            image = still_image(paths[name]) if name in paths else None
            if image is None:
                missing += 1
                continue
            start = name.split("-")[-2]
            add_file(tar, f"{view}/{day}/{start}.mp4", Path(paths[name]).read_bytes())
            add_file(tar, f"{view}/{day}/{start}.jpg", image)
            rows.append((view, day, start, name, round(p, 5)))
    with open(OUT / "evidence.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["view", "day", "t", "name", "p"])
        writer.writerows(rows)
    print(len(rows), "clips saved,", missing, "missing")


if __name__ == "__main__":
    main()
