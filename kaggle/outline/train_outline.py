"""Train models that outline smoke, and mark where it is thick. Runs as a Kaggle kernel.

Models:
  unet     U-Net with a ResNet-34 encoder pretrained on ImageNet
  deeplab  DeepLabV3 with a ResNet-50 encoder pretrained on ImageNet
  scratch  the same U-Net without pretraining

Trained on IJmond crops with the two splits of the authors: "camera" tests on unseen cameras,
"time" on later days. Each pixel gets two outputs: smoke, and thick smoke (over 50% opacity).
The U-Net is then applied to the RISE clips to see if its smoke area agrees with their labels.
"""

import argparse
import csv
import functools
import glob
import hashlib
import json
import os
import re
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

ON_KAGGLE = Path("/kaggle/working").exists()
OUT = Path("/kaggle/working" if ON_KAGGLE else os.environ.get("SMOKE_OUT", "outputs/outline"))
IJMOND = Path("/tmp/ijmond" if ON_KAGGLE else os.environ.get("SMOKE_IJMOND", "data/ijmond"))
CLIPS = Path("/tmp/rise" if ON_KAGGLE else os.environ.get("SMOKE_CLIPS", "data/rise/clips"))
IJMOND_URL = "https://ndownloader.figshare.com/files/63066070"
IJMOND_MD5 = "20eb0e868e1fb8575612b9a4b77367e1"

SPLITS = {"camera": "split_by_camera", "time": "split_by_timestamp"}
CAMERAS = ("kooks_1", "kooks_2", "hoogovens_6_7")
RUNS = [("unet", 0), ("unet", 1), ("deeplab", 0), ("scratch", 0)]  # model, seed
KINDS = ("smoke", "thick")
THICK = 255  # mask value for opacity over 50%

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
THRESHOLD_BINS = 200
CLIP_SIZES = (360, 544)  # the 180 px clips are enlarged to these sizes
CLIP_SAMPLES = 6
MAX_HOURS = 9


# Data


@functools.cache
def crops_dir():
    return next(p for p in IJMOND.rglob("cropped") if p.is_dir())


def load_split(split):
    """Names of the train, validation and test crops."""
    folder = crops_dir() / "splits" / SPLITS[split]

    def names(pattern):
        lines = [line for path in folder.glob(pattern) for line in path.read_text().splitlines()]
        return sorted({Path(line.split()[0]).stem for line in lines if line.strip()})

    parts = names("train/100_*.txt"), names("val_*.txt"), names("test_*.txt")
    assert len(set().union(*parts)) == sum(map(len, parts)), "a crop is in two parts"
    return parts


def camera_and_day(name):
    camera = next(c for c in CAMERAS if name.startswith(c))
    return camera, re.search(r"__(\d{4}-\d\d-\d\d)T", name).group(1)


def read_crop(name):
    image = cv2.imread(str(crops_dir() / "images" / f"{name}.jpg"))
    mask = cv2.imread(str(crops_dir() / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    return image[..., ::-1], mask


def to_tensor(image):
    return torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1).copy() / 255)


class TrainCrops(torch.utils.data.Dataset):
    """Random square pieces, most of them centred near smoke."""

    def __init__(self, names, size):
        self.names, self.size = names, size

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        rng = np.random.default_rng(torch.randint(2**31, (1,)).item())
        image, mask = self.random_piece(*read_crop(self.names[i]), rng)
        if rng.random() < 0.35:
            image = self.lose_detail(image, rng)
        if rng.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        image = self.change_colour(image.astype(np.float32) / 255, rng)
        target = np.stack([mask > 0, mask == THICK]).astype(np.float32)
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(target)

    def random_piece(self, image, mask, rng):
        height, width = mask.shape
        scale = np.exp(rng.uniform(np.log(0.5), np.log(1.6)))
        side = int(min(height, width, self.size / scale))
        ys, xs = np.nonzero(mask)
        if len(ys) and rng.random() < 0.7:
            j = rng.integers(len(ys))
            y = ys[j] + rng.integers(-side // 3, side // 3 + 1)
            x = xs[j] + rng.integers(-side // 3, side // 3 + 1)
        else:
            y, x = rng.integers(height), rng.integers(width)
        top = int(np.clip(y - side // 2, 0, height - side))
        left = int(np.clip(x - side // 2, 0, width - side))
        piece = slice(top, top + side), slice(left, left + side)
        shrink = cv2.INTER_AREA if side > self.size else cv2.INTER_LINEAR
        size = (self.size, self.size)
        return (
            cv2.resize(image[piece], size, interpolation=shrink),
            cv2.resize(mask[piece], size, interpolation=cv2.INTER_NEAREST),
        )

    def lose_detail(self, image, rng):
        """Shrink and enlarge again, to look like low-resolution video."""
        small = int(self.size * rng.uniform(0.2, 0.6))
        image = cv2.resize(image, (small, small), interpolation=cv2.INTER_AREA)
        return cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)

    def change_colour(self, image, rng):
        image = image * rng.uniform(0.7, 1.3)
        mean = image.mean()
        image = (image - mean) * rng.uniform(0.75, 1.3) + mean
        grey = image.mean(2, keepdims=True)
        image = (image - grey) * rng.uniform(0.5, 1.4) + grey
        tint = rng.uniform(0.93, 1.07, 3).astype(np.float32)
        return np.clip(image * tint, 0, 1).astype(np.float32)


class WholeCrops(torch.utils.data.Dataset):
    """Full crops for testing. `low_res` reduces them to 30% of their size and back."""

    def __init__(self, names, low_res):
        self.names, self.low_res = names, low_res

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        image, mask = read_crop(self.names[i])
        if self.low_res:
            height, width = mask.shape
            image = cv2.resize(image, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        return to_tensor(image), torch.from_numpy(mask.copy())


class ClipFrames(torch.utils.data.Dataset):
    """Six frames spread over each RISE clip."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        video, frames = cv2.VideoCapture(self.paths[i]), []
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frames.append(frame)
        video.release()
        frames = frames or [np.zeros((180, 180, 3), np.uint8)]
        picks = np.linspace(0, len(frames) - 1, CLIP_SAMPLES).astype(int)
        picked = [cv2.resize(frames[j], (180, 180))[..., ::-1] for j in picks]
        return torch.from_numpy(np.stack(picked).copy())


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def crop_loader(names, workers, low_res=False):
    return torch.utils.data.DataLoader(
        WholeCrops(names, low_res), 1, num_workers=workers, worker_init_fn=worker_init
    )


# Models


class Up(nn.Module):
    """Double the size, add the encoder features of that size, then two convolutions."""

    def __init__(self, inputs, skip, outputs):
        super().__init__()

        def conv(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]

        self.net = nn.Sequential(*conv(inputs + skip, outputs), *conv(outputs, outputs))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.net(x if skip is None else torch.cat([x, skip], 1))


class UNet(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        net = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        self.enc = nn.ModuleList(
            [
                nn.Sequential(net.conv1, net.bn1, net.relu),
                nn.Sequential(net.maxpool, net.layer1),
                net.layer2,
                net.layer3,
                net.layer4,
            ]
        )
        self.up = nn.ModuleList(
            [Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64), Up(64, 64, 48), Up(48, 0, 32)]
        )
        self.head = nn.Conv2d(32, 2, 1)
        nn.init.constant_(self.head.bias, -4.0)  # smoke is rare

    def forward(self, x):
        features = []
        for stage in self.enc:
            x = stage(x)
            features.append(x)
        for up, skip in zip(self.up, [*features[3::-1], None]):
            x = up(x, skip)
        return self.head(x)


class DeepLab(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.enc = torchvision.models.segmentation.deeplabv3_resnet50(
            weights=None, weights_backbone="IMAGENET1K_V2" if pretrained else None, num_classes=2
        )
        self.head = self.enc.classifier
        nn.init.constant_(self.head[-1].bias, -4.0)

    def forward(self, x):
        return self.enc(x)["out"]


def build(kind, pretrained=True):
    if kind == "deeplab":
        return DeepLab(pretrained)
    return UNet(pretrained and kind == "unet")


def loss_fn(logits, target):
    """Cross-entropy plus a Dice loss over the whole batch."""
    p, dims = logits.sigmoid(), (0, 2, 3)
    overlap = (2 * (p * target).sum(dims) + 1) / (p.sum(dims) + target.sum(dims) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + (1 - overlap).mean()


# Evaluation


@torch.no_grad()
def predict(model, images, device):
    """Probabilities for images of any size. The encoder needs multiples of 32."""
    height, width = images.shape[-2:]
    x = (images.to(device) - MEAN.to(device)) / STD.to(device)
    mode = "reflect" if min(height, width) > 32 else "replicate"
    x = F.pad(x, (0, -width % 32, 0, -height % 32), mode=mode)
    with torch.autocast(device, torch.float16, enabled=device == "cuda"):
        logits = model(x)
    return logits[..., :height, :width].float().sigmoid()


def best_thresholds(model, names, device, workers):
    """(best F, threshold) for smoke and for thick smoke, from pixel counts per probability bin."""
    model.eval()
    shape = (2, 2, THRESHOLD_BINS)  # output, truth, bin
    counts = torch.zeros(shape, device=device, dtype=torch.float64)
    for image, mask in crop_loader(names, workers):
        p, mask = predict(model, image, device)[0], mask[0].to(device)
        for kind, truth in enumerate((mask > 0, mask == THICK)):
            bins = (p[kind] * THRESHOLD_BINS).long().clamp(max=THRESHOLD_BINS - 1)
            for value in (0, 1):
                counts[kind, value] += torch.bincount(
                    bins[truth == bool(value)], minlength=THRESHOLD_BINS
                )
    results = []
    for negative, positive in counts.cpu().numpy():
        tp, fp = positive[::-1].cumsum()[::-1], negative[::-1].cumsum()[::-1]
        f = 2 * tp / np.maximum(tp + fp + positive.sum(), 1)
        best = int(f[2:-2].argmax()) + 2
        results.append((float(f[best]), best / THRESHOLD_BINS))
    return results


def outline(p, thresholds):
    """Smoke and thick smoke masks. Thick smoke only counts inside the smoke outline."""
    smoke = p[..., 0, :, :] >= thresholds[0]
    return smoke, smoke & (p[..., 1, :, :] >= thresholds[1])


def pixel_counts(model, names, thresholds, device, workers, low_res=False):
    """True, predicted and correctly predicted pixels of every crop."""
    model.eval()
    rows = []
    for name, (image, mask) in zip(names, crop_loader(names, workers, low_res)):
        mask = mask[0].to(device)
        found = outline(predict(model, image, device)[0], thresholds)
        camera, day = camera_and_day(name)
        row = {"name": name, "cam": camera, "day": day, "px": mask.numel()}
        for kind, hit, truth in zip(KINDS, found, (mask > 0, mask == THICK)):
            row[f"t_{kind}"] = int(truth.sum())
            row[f"p_{kind}"] = int(hit.sum())
            row[f"tp_{kind}"] = int((hit & truth).sum())
        rows.append(row)
    return rows


def total_scores(rows, kind):
    true, pred, both = (sum(row[f"{c}_{kind}"] for row in rows) for c in ("t", "p", "tp"))
    return {
        "f": 2 * both / max(true + pred, 1),
        "iou": both / max(true + pred - both, 1),
        "precision": both / max(pred, 1),
        "recall": both / max(true, 1),
    }


def save_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def paint(image, smoke, thick):
    painted = image.astype(np.float32)
    painted[smoke] = painted[smoke] * 0.55 + np.array([255, 200, 0]) * 0.45
    painted[thick] = painted[thick] * 0.4 + np.array([255, 0, 0]) * 0.6
    return painted.astype(np.uint8)


def save_sheets(model, names, thresholds, tag, device, workers):
    """Image, drawn outline and predicted outline, side by side.

    One sheet runs from the worst to the best score, the other shows the largest false outlines.
    """

    def f_score(row):
        return 2 * row["tp_smoke"] / max(row["t_smoke"] + row["p_smoke"], 1)

    rows = pixel_counts(model, names, thresholds, device, workers)
    smoky = sorted((r for r in rows if r["t_smoke"] > 0.002 * r["px"]), key=f_score)
    clean = sorted((r for r in rows if not r["t_smoke"]), key=lambda r: -r["p_smoke"] / r["px"])
    spread = [smoky[int(i)] for i in np.linspace(0, len(smoky) - 1, min(12, len(smoky)))]
    for title, picked in (("scored", spread), ("clean_crops", clean[:6])):
        cells = []
        for row in picked:
            image, mask = read_crop(row["name"])
            p = predict(model, to_tensor(image)[None], device)[0].cpu().numpy()
            panels = [image, paint(image, mask > 0, mask == THICK)]
            panels.append(paint(image, *outline(p, thresholds)))
            cell = np.hstack([cv2.resize(panel, (240, 240)) for panel in panels]).copy()
            text = f"{row['cam']} {row['day']} F={f_score(row):.2f}"
            font, white = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)
            cv2.putText(cell, text, (5, 15), font, 0.42, white, 1, cv2.LINE_AA)
            cells.append(cell)
        if not cells:
            continue
        if len(cells) % 2:
            cells.append(np.zeros_like(cells[0]))
        sheet = np.vstack([np.hstack(cells[i : i + 2]) for i in range(0, len(cells), 2)])
        path = str(OUT / f"sheet_{title}_{tag}.jpg")
        cv2.imwrite(path, sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


# Training


def fit(model, kind, train, val, device, args):
    """Train and return the best weights, thresholds and epoch, judged on the validation crops."""
    smoky = np.array([(read_crop(name)[1] > 0).any() for name in train])
    print("train crops with smoke:", int(smoky.sum()), "of", len(train), flush=True)
    weights = np.where(smoky, 0.7 / max(smoky.sum(), 1), 0.3 / max((~smoky).sum(), 1))
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(train))

    encoder = [
        p
        for name, p in model.named_parameters()
        if name.startswith("enc.") and "classifier" not in name
    ]
    encoder_ids = {id(p) for p in encoder}
    decoder = [p for p in model.parameters() if id(p) not in encoder_ids]
    rates = [1e-3 if kind == "scratch" else 1e-4, 1e-3]
    optimizer = torch.optim.AdamW(
        [{"params": encoder, "lr": rates[0]}, {"params": decoder, "lr": rates[1]}],
        weight_decay=0.02,
    )
    loader = torch.utils.data.DataLoader(
        TrainCrops(train, args.size),
        args.batch_size,
        sampler=sampler,
        drop_last=True,
        num_workers=args.workers,
        worker_init_fn=worker_init,
        pin_memory=device == "cuda",
        persistent_workers=args.workers > 0,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, rates, total_steps=args.epochs * len(loader), pct_start=0.1
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    start, history, best = time.time(), [], {"score": -1}
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, target in loader:
            x = (x.to(device, non_blocking=True) - MEAN.to(device)) / STD.to(device)
            with torch.autocast(device, torch.float16, enabled=device == "cuda"):
                logits = model(x)
            loss = loss_fn(logits.float(), target.to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.item())
        if epoch % 2 and epoch != args.epochs:
            continue

        (f_smoke, t_smoke), (f_thick, t_thick) = best_thresholds(model, val, device, args.workers)
        history.append(
            {
                "epoch": epoch,
                "loss": round(sum(losses) / len(losses), 4),
                "val_f_smoke": round(f_smoke, 4),
                "val_f_thick": round(f_thick, 4),
                "sec": round(time.time() - start),
            }
        )
        print(history[-1], flush=True)
        score = f_smoke + 0.5 * f_thick
        if score > best["score"]:
            best = {
                "score": score,
                "weights": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "thresholds": (t_smoke, t_thick),
                "epoch": epoch,
            }
    return best, history


def run(kind, split, seed, args):
    """Train one model on one split and save its test results."""
    start, device = time.time(), "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    torch.backends.cudnn.benchmark = True
    train, val, test = load_split(split)
    if args.limit:
        train, val, test = (
            part[:: max(len(part) // args.limit, 1)][: args.limit] for part in (train, val, test)
        )
    print(kind, split, seed, "train/val/test", len(train), len(val), len(test), flush=True)

    model = build(kind, not args.no_pretraining).to(device)
    best, history = fit(model, kind, train, val, device, args)
    model.load_state_dict(best["weights"])

    OUT.mkdir(parents=True, exist_ok=True)
    tag, thresholds = f"{kind}_{split}_{seed}", best["thresholds"]
    result = {
        "kind": kind,
        "split": split,
        "seed": int(seed),
        "best_epoch": best["epoch"],
        "thresholds": thresholds,
        "history": history,
    }
    for part, names, low_res in (
        ("val", val, False),
        ("test", test, False),
        ("test_lowres", test, True),
    ):
        rows = pixel_counts(model, names, thresholds, device, args.workers, low_res)
        save_csv(OUT / f"areas_{tag}_{part}.csv", rows)
        result[part] = {name: total_scores(rows, name) for name in KINDS}
    result["minutes"] = round((time.time() - start) / 60, 1)
    (OUT / f"outline_{tag}.json").write_text(json.dumps(result, indent=1))
    print(tag, "test F", round(result["test"]["smoke"]["f"], 3), flush=True)

    if kind == "unet" and int(seed) == 0:
        checkpoint = {
            "model": best["weights"],
            "kind": kind,
            "split": split,
            "thresholds": thresholds,
        }
        torch.save(checkpoint, OUT / f"outline_{tag}.pt")
        save_sheets(model, test, thresholds, tag, device, args.workers)


def measure_clips(tag, args, batch_size=8):
    """Smoke area, thick smoke area and mean probability for every labelled RISE clip."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(OUT / f"outline_{tag}.pt", map_location="cpu", weights_only=False)
    model = build(checkpoint["kind"], pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    paths = sorted(glob.glob(str(CLIPS / "**/*.mp4"), recursive=True))
    paths = [p for p in paths if not Path(p).name.startswith("._")][: args.limit or None]
    rows = [{"name": Path(p).stem} for p in paths]
    loader = torch.utils.data.DataLoader(
        ClipFrames(paths), batch_size, num_workers=args.workers, worker_init_fn=worker_init
    )
    for size in CLIP_SIZES:
        remaining = iter(rows)
        for clips in loader:
            frames = clips.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
            frames = F.interpolate(
                frames.to(device), (size, size), mode="bilinear", align_corners=False
            )
            p = predict(model, frames, device)
            smoke, thick = outline(p, checkpoint["thresholds"])
            measures = torch.stack([smoke.float(), thick.float(), p[:, 0]])
            measures = measures.mean((2, 3)).view(3, len(clips), CLIP_SAMPLES).mean(2)
            for area, thick_area, soft in measures.T.tolist():
                row = next(remaining)
                row[f"area_{size}"] = round(area, 6)
                row[f"thick_{size}"] = round(thick_area, 6)
                row[f"soft_{size}"] = round(soft, 6)
    save_csv(OUT / f"rise_{tag}.csv", rows)


# Kaggle job


def run_jobs(jobs, deadline):
    """Run this script with each list of arguments, one at a time per GPU."""
    gpus = max(torch.cuda.device_count(), 1)
    waiting, running, failed = list(jobs), {}, []
    while waiting or running:
        for gpu in range(gpus):
            if gpu in running and running[gpu][0].poll() is not None:
                process, job = running.pop(gpu)
                if process.returncode:
                    failed.append(job)
            if gpu not in running and waiting and time.time() < deadline:
                job = waiting.pop(0)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
                running[gpu] = (subprocess.Popen([sys.executable, __file__, *job], env=env), job)
        if waiting and not running:
            break
        time.sleep(3)
    print("failed:", failed, "| not run:", waiting, flush=True)


def download_ijmond():
    IJMOND.mkdir(parents=True, exist_ok=True)
    archive = Path("/tmp/ijmond.tar.gz")
    subprocess.run(["wget", "-q", "--tries=5", "-c", "-O", str(archive), IJMOND_URL], check=True)
    assert hashlib.md5(archive.read_bytes()).hexdigest() == IJMOND_MD5, "the download is damaged"
    with tarfile.open(archive) as tar:
        tar.extractall(IJMOND, filter="data")


def unpack_labelled_clips():
    archive = Path(glob.glob("/kaggle/input/**/videos.tar.gz", recursive=True)[0])
    metadata = json.loads((archive.parent / "metadata.json").read_text())
    labelled = {clip["file_name"] for clip in metadata}
    CLIPS.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in tar:
            if member.isfile() and Path(member.name).stem in labelled:
                tar.extract(member, CLIPS, filter="data")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs=3, metavar=("MODEL", "SPLIT", "SEED"))
    parser.add_argument("--clips", metavar="TAG", help="measure the RISE clips with a saved model")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="items per part, for a quick test")
    parser.add_argument("--no-pretraining", action="store_true")
    args, _ = parser.parse_known_args()
    if args.run:
        return run(*args.run, args)
    if args.clips:
        return measure_clips(args.clips, args)

    deadline = time.time() + MAX_HOURS * 3600
    download_ijmond()
    run_jobs([["--run", kind, s, str(seed)] for kind, seed in RUNS for s in SPLITS], deadline)
    unpack_labelled_clips()
    run_jobs([["--clips", f"unet_{split}_0"] for split in SPLITS], deadline)


if __name__ == "__main__":
    main()
