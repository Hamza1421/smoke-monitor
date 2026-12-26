"""Dashboard server. Run `python app/server.py` and open http://127.0.0.1:8790."""

import json
import os
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "kaggle/detector")]

import normal  # noqa: E402

RESULTS = ROOT / "results"
EVIDENCE = ROOT / "outputs/evidence"
WEIGHTS = ROOT / "kaggle/detector/output/smoke_r2plus1d_s3.pt"
WEB = ROOT / "app/web/dist"

MAX_UPLOAD = 200 * 2**20
MAX_FRAMES = 200_000
MIN_LABELS = 15


def load_clips():
    clips = pd.read_csv(RESULTS / "scores.csv.gz")
    # The other two plants have only 4 or 5 days, too few for a normal.
    return normal.mark_clips(clips[clips.view.str.startswith("0-")])


def load_evidence():
    path = EVIDENCE / "evidence.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["view", "day", "t", "p"])


CLIPS, SAVED = load_clips(), load_evidence()
VIEWS = sorted(CLIPS.view.unique(), key=lambda view: int(view.split("-")[1]))
DAYS = sorted(CLIPS.day.unique())
DAILY = normal.daily_share(CLIPS).set_index(["view", "day"])
SHARES = DAILY.share.unstack().reindex(index=VIEWS, columns=DAYS)

app = FastAPI(title="Smoke Monitor")


def rounded(value, digits=1):
    return None if value is None or pd.isna(value) else round(float(value), digits)


def round_floats(values):
    return {k: rounded(v) if isinstance(v, float) else v for k, v in values.items()}


def day_verdict(view, day, baseline):
    history = SHARES.loc[view]
    history = history[history.index < day] if baseline == "earlier" else history.drop(day)
    return round_floats(normal.judge(SHARES.at[view, day], history))


@app.get("/api/ledger")
def ledger(normal_days: str = "all"):
    rows = []
    for view in VIEWS:
        cells = []
        for day, share in SHARES.loc[view].items():
            if pd.isna(share):
                cells.append(None)
                continue
            verdict = day_verdict(view, day, normal_days)
            cells.append(
                {
                    "share": rounded(share),
                    "clips": int(DAILY.at[(view, day), "clips"]),
                    "status": verdict["status"],
                    "rise": verdict.get("rise"),
                    "normal": verdict.get("normal"),
                }
            )
        low, usual, high = SHARES.loc[view].quantile([0.1, 0.5, 0.9])
        rows.append(
            {
                "id": view,
                "usual": rounded(usual),
                "low": rounded(low),
                "high": rounded(high),
                "cells": cells,
            }
        )
    from_hour, to_hour = normal.WATCH_HOURS
    return {"days": DAYS, "views": rows, "from_hour": from_hour, "to_hour": to_hour}


@app.get("/api/day/{view}/{day}")
def one_day(view: str, day: str, normal_days: str = "all"):
    if view not in VIEWS or day not in DAYS:
        raise HTTPException(404, "No such view or day")

    result = {"view": view, "day": day}
    if (view, day) in DAILY.index:
        row = DAILY.loc[(view, day)]
        result |= {
            "share": rounded(row.share),
            "clips": int(row.clips),
            "blind": int(row.blind),
            "hours": rounded(row.clips * normal.CLIP_MINUTES / 60),
            "labels": int(row.labels),
            "people": rounded(row.people) if row.labels >= MIN_LABELS else None,
        }

    clips = CLIPS[(CLIPS.view == view) & (CLIPS.day == day)].sort_values("t")
    saved = SAVED[(SAVED.view == view) & (SAVED.day == day)].sort_values("t")
    media = f"/media/{view}/{day}"
    return result | {
        "verdict": day_verdict(view, day, normal_days),
        "history": [
            {"day": d, "share": rounded(share)} for d, share in SHARES.loc[view].dropna().items()
        ],
        "timeline": [
            {"t": int(c.t), "p": rounded(c.p, 3), "blind": bool(c.blind), "used": bool(c.used)}
            for c in clips.itertuples()
        ],
        "evidence": [
            {
                "t": int(c.t),
                "p": rounded(c.p, 3),
                "video": f"{media}/{c.t}.mp4",
                "poster": f"{media}/{c.t}.jpg",
            }
            for c in saved.itertuples()
        ],
    }


@app.get("/api/compare")
def compare(view: str, a1: str, a2: str, b1: str, b2: str):
    """Compare the days a1 to a2 with the days b1 to b2, for one view or for "all"."""
    if view != "all" and view not in VIEWS:
        raise HTTPException(404, "No such view")
    shares = (SHARES.mean() if view == "all" else SHARES.loc[view]).dropna()
    before, after = shares[a1:a2], shares[b1:b2]
    if set(before.index) & set(after.index):
        raise HTTPException(422, "The two periods share days")

    result = normal.compare(before, after)
    p_value = rounded(result.get("p"), 3)
    points = []
    for day, share in shares.items():
        group = "before" if day in before.index else "after" if day in after.index else None
        points.append({"day": day, "share": rounded(share), "group": group})
    return {"view": view, **round_floats(result), "p": p_value, "points": points}


@app.get("/api/accuracy")
def accuracy():
    report = {}
    for name in ("detector_checks", "indicators", "alerts"):
        path = RESULTS / f"{name}.json"
        report[name] = json.loads(path.read_text()) if path.exists() else None
    return report


def read_frames(data, count, size=180):
    """`count` evenly spaced frames, cropped to the middle square. Also the number of frames and fps."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip"
        path.write_bytes(data)
        video = cv2.VideoCapture(str(path))
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS)
        wanted = set(np.linspace(0, total - 1, count).round().astype(int)) if total > 0 else None

        frames, index = [], 0
        while index < MAX_FRAMES and video.grab():
            if wanted is None or index in wanted:
                ok, frame = video.retrieve()
                if ok:
                    height, width = frame.shape[:2]
                    side = min(height, width)
                    top, left = (height - side) // 2, (width - side) // 2
                    square = frame[top : top + side, left : left + side]
                    square = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
                    frames.append(square[..., ::-1])
            index += 1
        video.release()
    if len(frames) < 2:
        raise HTTPException(422, "This file could not be read as a video, try an MP4 file")
    picks = np.linspace(0, len(frames) - 1, count).round().astype(int)
    return np.stack([frames[i] for i in picks]), index, fps


class Detector:
    """Loads the video model on first use."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model = None

    def score(self, frames):
        import torch
        import train_rise

        with self.lock, torch.no_grad():
            if self.model is None:
                model = train_rise.build("r2plus1d", pretrained=False)
                model.load_state_dict(torch.load(WEIGHTS, map_location="cpu")["model"])
                self.model = model.eval()
            clip = torch.from_numpy(frames.copy())[None]
            halves = [train_rise.to_input(clip[:, start::2], False) for start in (0, 1)]
            return float(sum(torch.sigmoid(self.model(half)) for half in halves) / 2)


detector = Detector()


@app.post("/api/check")
def check(file: UploadFile):
    """Smoke score of an uploaded clip."""
    if not WEIGHTS.exists():
        raise HTTPException(503, "The model weights are missing, see the README")
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "The file is over 200 MB")
    frames, total, fps = read_frames(data, count=36)
    score = detector.score(frames)
    return {
        "score": round(score, 3),
        "smoke": score >= normal.SMOKE_THRESHOLD,
        "seconds": round(total / fps, 1) if fps else None,
        "frames": total,
    }


if EVIDENCE.exists():
    app.mount("/media", StaticFiles(directory=EVIDENCE), name="media")
if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8790)), log_level="warning")
