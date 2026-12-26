"""Train and test the smoke detector on RISE clips. Runs as a Kaggle kernel.

Models:
  r2plus1d   R(2+1)D-18 pretrained on Kinetics-400, 18 frames per clip
  avgframes  ResNet-18 on the same frames, features averaged
  still      ResNet-18 on the middle frame only

Labels and splits follow split_metadata.py of the RISE authors, so that the F-scores can be
compared with the published ones.
"""

import argparse
import collections
import csv
import glob
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import average_precision_score, roc_auc_score

ON_KAGGLE = Path("/kaggle/working").exists()
OUT = Path("/kaggle/working" if ON_KAGGLE else os.environ.get("SMOKE_OUT", "outputs/detector"))
CLIPS = Path("/tmp/rise" if ON_KAGGLE else os.environ.get("SMOKE_CLIPS", "data/rise/clips"))

CLIP_FRAMES = 36
INPUT_FRAMES = 18
INPUT_SIZE = 144
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1)

OTHER_PLANTS = ["1-0", "2-0", "2-1", "2-2"]  # always in the test set of the view splits
VIEW_SPLITS = {  # validation views, test views
    "s0": (["0-4", "0-10"], ["0-1", "0-7", "0-13"]),
    "s1": (["0-5", "0-11"], ["0-2", "0-9", "0-14"]),
    "s2": (["0-3", "0-8"], ["0-0", "0-6", "0-12"]),
    "s4": (["0-7", "0-9"], ["0-4", "0-8", "0-10"]),
    "s5": (["0-4", "0-6"], ["0-3", "0-5", "0-11"]),
}
# F-scores of RGB-TC, table 9 in the RISE paper
PUBLISHED = {"s0": 0.81, "s1": 0.84, "s2": 0.84, "s3": 0.87, "s4": 0.81, "s5": 0.77}

MAX_HOURS = 10
RUNS = [
    ("r2plus1d", "s3"),
    ("r2plus1d", "s0"),
    ("avgframes", "s3"),
    ("avgframes", "s0"),
    ("still", "s3"),
    ("still", "s0"),
    ("r2plus1d", "s5"),
    ("r2plus1d", "s4"),
    ("r2plus1d", "s2"),
    ("r2plus1d", "s1"),
]


# Data


def load_labels(path):
    """Labelled clips. A researcher's label overrules the volunteers' vote."""
    researcher = {47: 1, 23: 1, 32: 0, 16: 0}
    volunteer = {23: 1, 19: 1, 16: 0, 20: 0}
    rows = []
    for clip in json.loads(Path(path).read_text()):
        label = researcher.get(clip["label_state_admin"])
        if label is None:
            label = volunteer.get(clip["label_state"])
        if label is None:
            continue
        parts = clip["file_name"].split("-")
        rows.append(
            {
                "name": clip["file_name"],
                "y": label,
                "view": "-".join(parts[:2]),
                "day": "-".join(parts[2:5]),
                "t": clip["start_time"],
            }
        )
    return rows


def split_rows(rows, split):
    """Train, validation and test rows. s3 splits by date, the others by camera view."""
    if split == "s3":
        key = "day"
        days = sorted({r["day"] for r in rows}, reverse=True)
        n_test, n_val = int(len(days) * 0.35), int(len(days) * 0.07)
        test, val = set(days[:n_test]), set(days[n_test : n_test + n_val])
    else:
        key = "view"
        val, test = map(set, VIEW_SPLITS[split])
        test |= set(OTHER_PLANTS)
    return (
        [r for r in rows if r[key] not in val | test],
        [r for r in rows if r[key] in val],
        [r for r in rows if r[key] in test],
    )


def index_clips():
    paths = glob.glob(str(CLIPS / "**/*.mp4"), recursive=True)
    return {Path(p).stem: p for p in paths if not Path(p).name.startswith("._")}


def read_clip(path):
    """All frames as uint8 RGB, shape (36, 180, 180, 3). An unreadable clip comes back black."""
    video, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if frame.shape[:2] != (180, 180):
            frame = cv2.resize(frame, (180, 180))
        frames.append(frame)
    video.release()
    if not frames:
        return np.zeros((CLIP_FRAMES, 180, 180, 3), np.uint8)
    if len(frames) != CLIP_FRAMES:
        picks = np.linspace(0, len(frames) - 1, CLIP_FRAMES).round().astype(int)
        frames = [frames[i] for i in picks]
    return np.stack(frames)[..., ::-1]


class ClipDataset(torch.utils.data.Dataset):
    """Training clips keep every second frame, starting at the first or second one."""

    def __init__(self, rows, paths, train):
        self.rows, self.paths, self.train = rows, paths, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        clip = read_clip(self.paths[row["name"]])
        if self.train:
            clip = clip[torch.randint(2, (1,)).item() :: 2]
        return torch.from_numpy(clip.copy()), float(row["y"])


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def augment(frames, batch, time_steps):
    """One random crop, flip and colour change per clip, the same for all its frames."""
    device = frames.device

    def uniform(low, high, shape=(batch,)):
        return torch.empty(*shape, device=device).uniform_(low, high)

    scale_y = uniform(0.65, 1.0)
    scale_x = (scale_y * uniform(0.85, 1.18)).clamp(max=1.0)
    flip = (torch.rand(batch, device=device) < 0.5).float() * -2 + 1
    theta = torch.zeros(batch, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 1, 1] = scale_x * flip, scale_y
    theta[:, 0, 2] = (1 - scale_x) * uniform(-1, 1)
    theta[:, 1, 2] = (1 - scale_y) * uniform(-1, 1)
    grid = F.affine_grid(
        theta.repeat_interleave(time_steps, 0),
        (batch * time_steps, 3, INPUT_SIZE, INPUT_SIZE),
        align_corners=False,
    )
    clips = F.grid_sample(frames, grid, padding_mode="border", align_corners=False)
    clips = clips.view(batch, time_steps, 3, INPUT_SIZE, INPUT_SIZE)

    per_clip = (batch, 1, 1, 1, 1)
    clips = clips * uniform(0.75, 1.25, per_clip)  # brightness
    mean = clips.mean((1, 2, 3, 4), keepdim=True)
    clips = (clips - mean) * uniform(0.75, 1.25, per_clip) + mean  # contrast
    grey = clips.mean(2, keepdim=True)
    return ((clips - grey) * uniform(0.7, 1.3, per_clip) + grey).clamp(0, 1)  # saturation


def to_input(clips, train):
    """uint8 clips (B, T, H, W, 3) to normalised model input (B, 3, T, 144, 144)."""
    batch, time_steps = clips.shape[:2]
    frames = clips.permute(0, 1, 4, 2, 3).flatten(0, 1).float().div_(255)
    if train:
        x = augment(frames, batch, time_steps)
    else:
        size = (INPUT_SIZE, INPUT_SIZE)
        x = F.interpolate(frames, size, mode="bilinear", antialias=True, align_corners=False)
        x = x.view(batch, time_steps, 3, *size)
    return (x.transpose(1, 2) - MEAN.to(x)) / STD.to(x)


# Models


class PhotoModel(nn.Module):
    """ResNet-18 on single frames, with the features averaged over time."""

    def __init__(self, middle_only):
        super().__init__()
        self.middle_only = middle_only
        self.net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        self.net.fc = nn.Identity()
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))

    def forward(self, x):
        if self.middle_only:
            middle = x.shape[2] // 2
            x = x[:, :, middle : middle + 1]
        batch, _, time_steps = x.shape[:3]
        features = self.net(x.transpose(1, 2).flatten(0, 1))
        return self.fc(features.view(batch, time_steps, -1).mean(1))


def build(kind, pretrained=True):
    if kind != "r2plus1d":
        return PhotoModel(middle_only=kind == "still")
    weights = "KINETICS400_V1" if pretrained else None
    model = torchvision.models.video.r2plus1d_18(weights=weights)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))
    return model


def smoke_probability(model, clips):
    """Average over the odd and the even frames of each clip."""
    device = clips.device.type
    with torch.autocast(device, torch.float16, enabled=device == "cuda"):
        halves = [model(to_input(clips[:, start::2], False)).float() for start in (0, 1)]
    return (sum(torch.sigmoid(h) for h in halves) / 2).squeeze(1)


# Training


def scores(y, p, threshold=0.5):
    y, hit = np.asarray(y).astype(bool), np.asarray(p) >= threshold
    tp, fp, fn = int((hit & y).sum()), int((hit & ~y).sum()), int((~hit & y).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    both_classes = len(set(y.tolist())) == 2
    return {
        "n": len(y),
        "smoke": int(y.sum()),
        "precision": precision,
        "recall": recall,
        "f": 2 * precision * recall / max(precision + recall, 1e-9),
        "acc": float((hit == y).mean()),
        "auc": float(roc_auc_score(y, p)) if both_classes else None,
        "ap": float(average_precision_score(y, p)) if both_classes else None,
    }


@torch.no_grad()
def predict(model, rows, paths, device, batch_size, workers):
    model.eval()
    loader = torch.utils.data.DataLoader(
        ClipDataset(rows, paths, train=False),
        batch_size,
        num_workers=workers,
        worker_init_fn=worker_init,
        pin_memory=device == "cuda",
    )
    batches = [smoke_probability(model, c.to(device, non_blocking=True)).cpu() for c, _ in loader]
    return torch.cat(batches).numpy()


def fit(model, train, val, paths, device, args):
    """Train and return the weights and validation scores of the best epoch."""
    head = [p for name, p in model.named_parameters() if name.startswith("fc.")]
    body = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    rates = [1e-4, 1e-3]
    optimizer = torch.optim.AdamW(
        [{"params": body, "lr": rates[0]}, {"params": head, "lr": rates[1]}], weight_decay=0.05
    )
    loader = torch.utils.data.DataLoader(
        ClipDataset(train, paths, train=True),
        args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        worker_init_fn=worker_init,
        pin_memory=device == "cuda",
        persistent_workers=args.workers > 0,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, rates, total_steps=args.epochs * len(loader), pct_start=0.15
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    start, history = time.time(), []
    best_f, best_weights, best_predictions = -1, None, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = count = 0
        for clips, y in loader:
            x = to_input(clips.to(device, non_blocking=True), True)
            y = y.float().to(device)
            with torch.autocast(device, torch.float16, enabled=device == "cuda"):
                logits = model(x).squeeze(1).float()
                loss = F.binary_cross_entropy_with_logits(logits, y * 0.9 + 0.05)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item() * len(y)
            count += len(y)

        predictions = predict(model, val, paths, device, args.batch_size * 2, args.workers)
        result = scores([r["y"] for r in val], predictions)
        history.append(
            {
                "epoch": epoch,
                "loss": total / count,
                "val_f": result["f"],
                "val_auc": result["auc"],
                "sec": round(time.time() - start),
            }
        )
        print(history[-1], flush=True)
        if result["f"] > best_f:
            best_f, best_predictions = result["f"], predictions
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_weights, best_predictions, history


def grouped_scores(rows, predictions, key):
    groups = collections.defaultdict(lambda: ([], []))
    for row, p in zip(rows, predictions):
        groups[row[key]][0].append(row["y"])
        groups[row[key]][1].append(p)
    return {name: scores(*groups[name]) for name in sorted(groups)}


def run(kind, split, args):
    """Train one model on one split and save its weights, predictions and test scores."""
    start, device = time.time(), "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = True

    paths = index_clips()
    rows = [r for r in load_labels(args.labels) if r["name"] in paths]
    train, val, test = (part[: args.limit or None] for part in split_rows(rows, split))
    print(kind, split, "train/val/test", len(train), len(val), len(test), flush=True)

    model = build(kind).to(device)
    weights, val_predictions, history = fit(model, train, val, paths, device, args)
    model.load_state_dict(weights)
    test_predictions = predict(model, test, paths, device, args.batch_size * 2, args.workers)

    result = {
        "kind": kind,
        "split": split,
        "published_f": PUBLISHED[split],
        "val": scores([r["y"] for r in val], val_predictions),
        "test": scores([r["y"] for r in test], test_predictions),
        "history": history,
        "minutes": round((time.time() - start) / 60, 1),
        "test_by_view": grouped_scores(test, test_predictions, "view"),
        "test_by_day": grouped_scores(test, test_predictions, "day"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{kind}_{split}"
    (OUT / f"result_{tag}.json").write_text(json.dumps(result, indent=1))
    with open(OUT / f"pred_{tag}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["part", "name", "view", "day", "t", "y", "p"])
        for part, part_rows, predictions in (
            ("val", val, val_predictions),
            ("test", test, test_predictions),
        ):
            for r, p in zip(part_rows, predictions):
                writer.writerow([part, r["name"], r["view"], r["day"], r["t"], r["y"], f"{p:.5f}"])
    if kind == "r2plus1d":
        checkpoint = {
            "model": weights,
            "kind": kind,
            "split": split,
            "frames": INPUT_FRAMES,
            "size": INPUT_SIZE,
        }
        torch.save(checkpoint, OUT / f"smoke_{tag}.pt")
    print(tag, "test F", round(result["test"]["f"], 3), "published", PUBLISHED[split], flush=True)


# Example sheets


def gradcam(model, clip, device):
    """Heat map of the last convolution block for the smoke score."""
    kept = {}

    def keep(_module, _inputs, output):
        kept["features"] = output
        output.register_hook(lambda gradient: kept.update(gradient=gradient))

    handle = model.layer4.register_forward_hook(keep)
    model.zero_grad()
    model(to_input(clip[None, ::2].to(device), False)).sum().backward()
    handle.remove()
    weight = kept["gradient"].mean((2, 3, 4), keepdim=True)
    heat = (kept["features"] * weight).sum(1).clamp(min=0).mean(1)[0]
    return (heat / heat.max().clamp(min=1e-6)).detach().float().cpu().numpy()


def pick_examples(rows, count=16, per_view=3):
    picked, seen = [], collections.Counter()
    for row in rows:
        if seen[row["view"]] < per_view and len(picked) < count:
            picked.append(row)
            seen[row["view"]] += 1
    return picked


def example_strip(model, row, path, device):
    """Three frames of a clip and the heat map over the middle one."""
    clip = read_clip(path)
    heat = cv2.resize(gradcam(model, torch.from_numpy(clip.copy()), device), (180, 180))
    heat = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    frames = [cv2.cvtColor(clip[i].copy(), cv2.COLOR_RGB2BGR) for i in (4, 18, 31)]
    frames.append(cv2.addWeighted(frames[1], 0.55, heat, 0.45, 0))
    text = f"{row['view']} {row['day']} p={row['p']:.2f}"
    font, white = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)
    cv2.putText(frames[0], text, (4, 14), font, 0.4, white, 1, cv2.LINE_AA)
    return np.hstack([*frames, np.full((180, 8, 3), 255, np.uint8)])


def save_sheets(tag):
    """Pictures of the worst false alarms, the worst misses and some correct clips."""
    device, paths = "cuda" if torch.cuda.is_available() else "cpu", index_clips()
    checkpoint = torch.load(OUT / f"smoke_{tag}.pt", map_location="cpu")
    model = build(checkpoint["kind"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    with open(OUT / f"pred_{tag}.csv") as file:
        rows = [{**r, "p": float(r["p"])} for r in csv.DictReader(file) if r["part"] == "test"]
    rows.sort(key=lambda r: -r["p"])
    clean, smoky = ([r for r in rows if r["y"] == y] for y in ("0", "1"))
    groups = {
        "false_alarms": clean,
        "missed": smoky[::-1],
        "correct": smoky[:: max(len(smoky) // 48, 1)],
    }
    for name, group in groups.items():
        strips = [example_strip(model, r, paths[r["name"]], device) for r in pick_examples(group)]
        if not strips:
            continue
        if len(strips) % 2:
            strips.append(np.zeros_like(strips[0]))
        sheet = np.vstack([np.hstack(strips[i : i + 2]) for i in range(0, len(strips), 2)])
        cv2.imwrite(str(OUT / f"{name}_{tag}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


# Kaggle job


def run_jobs(jobs, deadline, ready=None):
    """Run each command line on a free GPU, one at a time per GPU.

    `ready(job, finished)` can hold a job back until the ones it needs have finished.
    """
    gpus = max(torch.cuda.device_count(), 1)
    waiting, running, finished, failed = list(jobs), {}, [], []
    while waiting or running:
        for gpu in range(gpus):
            if gpu in running and running[gpu][0].poll() is not None:
                process, job = running.pop(gpu)
                (failed if process.returncode else finished).append(job)
            options = [job for job in waiting if ready is None or ready(job, finished)]
            if gpu not in running and options and time.time() < deadline:
                job = options[0]
                waiting.remove(job)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
                running[gpu] = (subprocess.Popen([sys.executable, *job], env=env), job)
        if waiting and not running:
            break
        time.sleep(3)
    print("failed:", failed, "| not run:", waiting, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs=2, metavar=("MODEL", "SPLIT"))
    parser.add_argument("--sheets", metavar="TAG")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="clips per part, for a quick test")
    parser.add_argument("--labels", default=CLIPS / "metadata.json")
    args, _ = parser.parse_known_args()
    if args.run:
        return run(*args.run, args)
    if args.sheets:
        return save_sheets(args.sheets)

    start = time.time()
    archive = Path(glob.glob("/kaggle/input/**/videos.tar.gz", recursive=True)[0])
    CLIPS.mkdir(parents=True, exist_ok=True)
    (CLIPS / "metadata.json").write_bytes((archive.parent / "metadata.json").read_bytes())
    labelled = {r["name"] for r in load_labels(CLIPS / "metadata.json")}
    with tarfile.open(archive) as tar:
        for member in tar:
            if member.isfile() and Path(member.name).stem in labelled:
                tar.extract(member, CLIPS, filter="data")
    assert labelled <= set(index_clips()), "labelled clips are missing from the archive"

    run_jobs([[__file__, "--run", *job] for job in RUNS], start + MAX_HOURS * 3600)
    for tag in ("r2plus1d_s3", "r2plus1d_s0"):
        if (OUT / f"smoke_{tag}.pt").exists():
            subprocess.run([sys.executable, __file__, "--sheets", tag])


if __name__ == "__main__":
    main()
