"""Smoke score for all 96,349 RISE clips, labelled or not. Runs as a Kaggle kernel.

Each view is scored by one model that never trained on it, so the days of a view stay comparable.
The two other plants are scored by all five models. The detector kernel only keeps the weights of
s0 and s3, so s1, s2, s4 and s5 are trained here first.
"""

import argparse
import csv
import glob
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import train_rise as rise

TRAIN_HERE = ("s1", "s2", "s4", "s5")
KAGGLE_INPUT = "/kaggle/input/**/"


class NamedClips(torch.utils.data.Dataset):
    """Clips with their brightness, contrast and detail. Fog and darkness lower the last two."""

    def __init__(self, names, paths):
        self.names, self.paths = names, paths

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        clip = rise.read_clip(self.paths[self.names[i]])
        grey = clip[::7].astype(np.float32).mean(3)
        detail = np.mean([cv2.Laplacian(frame, cv2.CV_32F).std() for frame in grey])
        quality = [grey.mean(), grey.std((1, 2)).mean(), detail]
        return torch.from_numpy(clip.copy()), torch.tensor(quality)


def load_model(split, device):
    name = f"smoke_r2plus1d_{split}.pt"
    attached = map(Path, glob.glob(KAGGLE_INPUT + name, recursive=True))
    path = next(p for p in (rise.OUT / name, *attached) if p.exists())
    model = rise.build("r2plus1d", pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu")["model"])
    return model.to(device).eval()


@torch.no_grad()
def score(split, batch_size=32, workers=2, names=None):
    """Write days_<split>.csv for the test views of a split, or for the given clips."""
    device, paths = "cuda" if torch.cuda.is_available() else "cpu", rise.index_clips()
    model = load_model(split, device)
    if names is None:
        views = {*rise.VIEW_SPLITS[split][1], *rise.OTHER_PLANTS}
        names = sorted(n for n in paths if "-".join(n.split("-")[:2]) in views)
    loader = torch.utils.data.DataLoader(
        NamedClips(names, paths),
        batch_size,
        num_workers=workers,
        worker_init_fn=rise.worker_init,
        pin_memory=device == "cuda",
    )
    rise.OUT.mkdir(parents=True, exist_ok=True)
    with open(rise.OUT / f"days_{split}.csv", "w", newline="") as file:
        writer, remaining = csv.writer(file), iter(names)
        writer.writerow(["name", "p", "bright", "contrast", "detail"])
        for clips, quality in loader:
            p = rise.smoke_probability(model, clips.to(device, non_blocking=True))
            for value, row in zip(p.tolist(), quality.tolist()):
                writer.writerow([next(remaining), f"{value:.5f}", *(f"{q:.2f}" for q in row)])
    print("scored", split, len(names), "clips", flush=True)


def check_weights():
    """The attached s0 weights must reproduce the detector kernel's own test scores."""
    path = glob.glob(KAGGLE_INPUT + "pred_r2plus1d_s0.csv", recursive=True)[0]
    with open(path) as file:
        expected = {r["name"]: float(r["p"]) for r in csv.DictReader(file) if r["part"] == "test"}
    score("s0", names=sorted(expected)[:: len(expected) // 60])
    with open(rise.OUT / "days_s0.csv") as file:
        errors = [abs(float(r["p"]) - expected[r["name"]]) for r in csv.DictReader(file)]
    assert max(errors) < 0.05, f"scores differ by up to {max(errors):.3f}"
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", metavar="SPLIT")
    args, _ = parser.parse_known_args()
    if args.score:
        return score(args.score)

    start = time.time()
    archive = Path(glob.glob(KAGGLE_INPUT + "videos.tar.gz", recursive=True)[0])
    rise.CLIPS.mkdir(parents=True, exist_ok=True)
    (rise.CLIPS / "metadata.json").write_bytes((archive.parent / "metadata.json").read_bytes())
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(rise.CLIPS)], check=True)
    check_weights()

    training = {split: ["train_rise.py", "--run", "r2plus1d", split] for split in TRAIN_HERE}
    scoring = [["score_days.py", "--score", split] for split in ("s0", *TRAIN_HERE)]

    def ready(job, finished):
        needed = training.get(job[-1])
        return job[1] == "--run" or needed is None or needed in finished

    jobs = [*training.values(), *scoring]
    rise.run_jobs(jobs, start + rise.MAX_HOURS * 3600, ready)


if __name__ == "__main__":
    main()
