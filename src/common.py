"""Label rules, view groups and metrics shared by the evaluation scripts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
METADATA = ROOT / "data/rise/metadata_02242020.json"
DETECTOR = ROOT / "kaggle/detector/output"
OUTLINE = ROOT / "kaggle/outline/output"

OTHER_PLANTS = ["1-0", "2-0", "2-1", "2-2"]  # views of the two smaller plants
STEAM_VIEWS = ["0-11", "0-12", "0-13", "0-14"]  # mostly steam, hardly ever smoke
VIEW_SPLITS = ["s0", "s1", "s2", "s4", "s5"]  # s3 is the split by date

# Label states in the RISE metadata: researchers first, then volunteers (strong or weak vote).
RESEARCHER = {47: 1, 23: 1, 32: 0, 16: 0}
VOLUNTEER = {23: 1, 19: 1, 16: 0, 20: 0}
WEAK_VOTES = (19, 20)


def smoke_label(clip):
    """1 for smoke, 0 for no smoke, None when undecided. Researchers overrule volunteers."""
    label = RESEARCHER.get(clip["label_state_admin"])
    return VOLUNTEER.get(clip["label_state"]) if label is None else label


def load_labels(path=METADATA):
    """Labelled RISE clips: name, view, day, y, and whether the label is doubtful."""
    rows = []
    for clip in json.loads(Path(path).read_text()):
        label = smoke_label(clip)
        if label is None:
            continue
        researcher = RESEARCHER.get(clip["label_state_admin"])
        volunteer = VOLUNTEER.get(clip["label_state"])
        disagree = None not in (researcher, volunteer) and researcher != volunteer
        parts = clip["file_name"].split("-")
        rows.append(
            {
                "name": clip["file_name"],
                "view": "-".join(parts[:2]),
                "day": "-".join(parts[2:5]),
                "y": label,
                "doubtful": disagree or clip["label_state"] in WEAK_VOTES,
            }
        )
    return pd.DataFrame(rows)


def load_predictions(tag, part="test"):
    """Predictions written by kaggle/detector/train_rise.py, for example tag "r2plus1d_s3"."""
    table = pd.read_csv(DETECTOR / f"pred_{tag}.csv")
    return table[table.part == part]


def f_score(y, hit):
    y, hit = np.asarray(y, bool), np.asarray(hit, bool)
    return float(2 * (hit & y).sum() / max(hit.sum() + y.sum(), 1))


def auc_within_views(table, column, min_each=10):
    """AUC inside each view, weighted by clips, so that knowing the view gives no advantage.

    Returns the mean, the lowest view and the number of views.
    """
    scores, sizes = [], []
    for _, group in table.groupby("view"):
        smoky = int((group.y == 1).sum())
        if min(smoky, len(group) - smoky) >= min_each:
            scores.append(roc_auc_score(group.y, group[column]))
            sizes.append(len(group))
    if not scores:
        return None, None, 0
    return float(np.average(scores, weights=sizes)), float(min(scores)), len(scores)


def save_json(name, report):
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=1, default=float)
    (RESULTS / name).write_text(text + "\n", encoding="utf-8")
