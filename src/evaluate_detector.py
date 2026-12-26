"""Test results of the smoke detector: overall, per plant, per view and per day.

Reads the predictions of kaggle/detector/train_rise.py and writes results/detector.json.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import DETECTOR, OTHER_PLANTS, STEAM_VIEWS, load_labels, save_json


def counts_to_scores(y, hit):
    tp, fp, fn = (hit & y).sum(), (hit & ~y).sum(), (~hit & y).sum()
    return {
        "n": len(y),
        "smoke": round(float(y.mean()), 2),
        "precision": round(float(tp / max(tp + fp, 1)), 3),
        "recall": round(float(tp / max(tp + fn, 1)), 3),
        "f": round(float(2 * tp / max(2 * tp + fp + fn, 1)), 3),
    }


def metrics(table, threshold=0.5):
    if table.empty:
        return {"n": 0}
    y = table.y.to_numpy(bool)
    scores = counts_to_scores(y, table.p.to_numpy() >= threshold)
    if 0 < y.mean() < 1:
        scores["auc"] = round(roc_auc_score(y, table.p), 3)
        scores["ap"] = round(average_precision_score(y, table.p), 3)
    return scores


def f_interval(table, unit, n=1000):
    """95% interval of F when whole days or views are resampled, as their clips are alike."""
    rng = np.random.default_rng(0)
    groups = [g[["y", "p"]].to_numpy() for _, g in table.groupby(unit)]
    values = []
    for _ in range(n):
        sample = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        values.append(counts_to_scores(sample[:, 0] > 0.5, sample[:, 1] >= 0.5)["f"])
    return [round(float(q), 3) for q in np.percentile(values, [2.5, 97.5])]


def best_threshold(table):
    y, p = table.y.to_numpy(bool), table.p.to_numpy()
    options = np.arange(0.05, 0.96, 0.01)
    return float(options[np.argmax([counts_to_scores(y, p >= t)["f"] for t in options])])


def evaluate(tag, predictions, doubtful):
    test = predictions[predictions.part == "test"]
    threshold = best_threshold(predictions[predictions.part == "val"])
    training = json.loads((DETECTOR / f"result_{tag}.json").read_text())
    steam = test[test.view.isin(STEAM_VIEWS)]
    is_other, is_doubtful = test.view.isin(OTHER_PLANTS), test.name.isin(doubtful)
    summary = {
        "run": tag,
        **metrics(test),
        "range95": f_interval(test, "day" if tag.endswith("s3") else "view"),
        "published": training["published_f"],
        "f_at_val_threshold": counts_to_scores(
            test.y.to_numpy(bool), test.p.to_numpy() >= threshold
        )["f"],
        "threshold": round(threshold, 2),
        "minutes": training["minutes"],
    }
    details = {
        "main_site": metrics(test[~is_other]),
        "other_plants": metrics(test[is_other]),
        "quiet_views_false_alarm_rate": (
            None if steam.empty else round(float((steam[steam.y == 0].p >= 0.5).mean()), 3)
        ),
        "clear_labels": metrics(test[~is_doubtful]),
        "doubtful_labels": metrics(test[is_doubtful]),
        "per_view": {view: metrics(g) for view, g in test.groupby("view")},
        "per_day": {day: metrics(g) for day, g in test.groupby("day")},
    }
    return summary, details


def main():
    labels = load_labels()
    doubtful = set(labels[labels.doubtful].name)
    summaries, report = [], {}
    for path in sorted(DETECTOR.glob("pred_*.csv")):
        tag = path.stem.removeprefix("pred_")
        summary, details = evaluate(tag, pd.read_csv(path), doubtful)
        summaries.append(summary)
        report[tag] = {**summary, **details}

    table = pd.DataFrame(summaries)
    video = table[table.run.str.startswith("r2plus1d")]
    print(table.to_string(index=False))
    print(f"\nMean F over {len(video)} splits: {video.f.mean():.3f}")
    print(f"Published by the RISE authors: {video.published.mean():.3f}")
    save_json("detector.json", report)


if __name__ == "__main__":
    main()
