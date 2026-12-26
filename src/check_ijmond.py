"""Unpack the IJmond segmentation set and check that images, masks and splits match."""

import argparse
import collections
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from common import ROOT

CAMERAS = ("kooks_1", "kooks_2", "hoogovens_6_7")
LOW_OPACITY, HIGH_OPACITY = 155, 255  # mask values


def inspect(image_path):
    mask_path = image_path.parent.parent / "masks" / f"{image_path.stem}.png"
    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
    if image is None or mask is None:
        return image_path.name, None
    values, counts = np.unique(mask, return_counts=True)
    return image_path.name, {
        "shape": image.shape[:2],
        "same_size": image.shape[:2] == mask.shape,
        "values": dict(zip(values.tolist(), counts.tolist())),
        "dark": float(image.mean()) < 8,
    }


def summarise(folder):
    images = sorted(p for p in (folder / "images").iterdir() if p.suffix in (".jpg", ".png"))
    with ThreadPoolExecutor(6) as pool:
        found = dict(pool.map(inspect, images))
    good = {name: info for name, info in found.items() if info}

    pixels = collections.Counter()
    for info in good.values():
        pixels.update(info["values"])
    total = sum(pixels.values())
    cameras = collections.Counter(
        next((c for c in CAMERAS if name.startswith(c)), "unknown") for name in good
    )
    return {
        "images": len(images),
        "unreadable_or_no_mask": [name for name, info in found.items() if not info],
        "size_mismatch": sum(not info["same_size"] for info in good.values()),
        "dark": sum(info["dark"] for info in good.values()),
        "shapes": collections.Counter(str(i["shape"]) for i in good.values()).most_common(5),
        "per_camera": dict(cameras),
        "with_low": sum(LOW_OPACITY in info["values"] for info in good.values()),
        "with_high": sum(HIGH_OPACITY in info["values"] for info in good.values()),
        "no_smoke": sum(set(info["values"]) == {0} for info in good.values()),
        "pixel_share": {str(v): round(n / total, 4) for v, n in pixels.most_common(6)},
        "other_mask_values": len(set(pixels) - {0, LOW_OPACITY, HIGH_OPACITY}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ijmond_seg.tar.gz from figshare")
    parser.add_argument("--data", type=Path, default=ROOT / "data/ijmond")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ijmond_check.json")
    args = parser.parse_args()

    if not args.data.exists():
        args.data.mkdir(parents=True)
        with tarfile.open(args.archive) as archive:
            archive.extractall(args.data, filter="data")
    root = next(p for p in args.data.rglob("test") if p.is_dir())

    report = {"raw": summarise(root), "cropped": summarise(root / "cropped")}
    report["split_files"] = {
        p.relative_to(root).as_posix(): len(p.read_text().splitlines())
        for p in sorted(root.rglob("*.txt"))
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
