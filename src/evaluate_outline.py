"""Test results of the smoke outline models, written to results/outline.json.

IJmond images have hand-drawn outlines. RISE clips only have smoke / no smoke labels, so there the
question is whether the outlined area is larger in clips with smoke.
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import OUTLINE, auc_within_views, load_labels, load_predictions, save_json


def rounded(value):
    return round(float(value), 3)


def pixel_scores(table, kind):
    """Scores with the pixels of all images added up."""
    true, pred, both = (table[f"{c}_{kind}"].sum() for c in ("t", "p", "tp"))
    return {
        "f": rounded(2 * both / max(true + pred, 1)),
        "iou": rounded(both / max(true + pred - both, 1)),
        "precision": rounded(both / max(pred, 1)),
        "recall": rounded(both / max(true, 1)),
    }


def f_interval(table, kind, n=1000):
    """95% interval of F when whole days are resampled."""
    days = table.groupby("day")[[f"t_{kind}", f"p_{kind}", f"tp_{kind}"]].sum().to_numpy(float)
    rng = np.random.default_rng(0)
    true, pred, both = days[rng.integers(len(days), size=(n, len(days)))].sum(1).T
    values = 2 * both / np.maximum(true + pred, 1)
    return [rounded(q) for q in np.percentile(values, [2.5, 97.5])]


def evaluate_run(path):
    tag = path.stem.removeprefix("outline_")
    training = json.loads(path.read_text())
    test = pd.read_csv(OUTLINE / f"areas_{tag}_test.csv")
    low_res = pd.read_csv(OUTLINE / f"areas_{tag}_test_lowres.csv")

    row = {"run": tag}
    for kind in ("smoke", "thick"):
        scores = pixel_scores(test, kind)
        row[f"{kind}_f"] = scores["f"]
        row[f"{kind}_iou"] = scores["iou"]
        row[f"{kind}_range"] = f_interval(test, kind)
        row[f"{kind}_low_f"] = pixel_scores(low_res, kind)["f"]

    clean, smoky = test[test.t_smoke == 0], test[test.t_smoke > 0]
    overall = pixel_scores(test, "smoke")
    row |= {
        "precision": overall["precision"],
        "recall": overall["recall"],
        "clean_crops": len(clean),
        "clean_with_false_outline": rounded((clean.p_smoke > 0.001 * clean.px).mean()),
        "smoke_crops_found": rounded((smoky.tp_smoke > 0).mean()),
        "area_rank_corr": rounded(spearmanr(test.t_smoke / test.px, test.p_smoke / test.px)[0]),
        "area_ratio": rounded(test.p_smoke.sum() / max(test.t_smoke.sum(), 1)),
        "epoch": training["best_epoch"],
        "minutes": training["minutes"],
    }
    cameras = {
        camera: {"crops": len(g), **pixel_scores(g, "smoke")} for camera, g in test.groupby("cam")
    }
    return row, cameras


def agreement_with_labels(areas, later_days):
    """AUC of every area measure against the RISE labels, next to the detector's own AUC."""
    rows = []
    for column in areas.columns:
        if column.split("_")[0] not in ("area", "thick", "soft"):
            continue
        within, _, _ = auc_within_views(areas, column)
        rows.append(
            {
                "measure": column,
                "clips": len(areas),
                "auc_all": rounded(roc_auc_score(areas.y, areas[column])),
                "auc_inside_view": rounded(within),
                "auc_s3_test": rounded(roc_auc_score(later_days.y, later_days[column])),
                "mean_smoke": round(areas[areas.y == 1][column].mean(), 5),
                "mean_clean": round(areas[areas.y == 0][column].mean(), 5),
            }
        )
    return rows


def daily_agreement(later_days, column, min_clips=10):
    """Does the mean area of a day follow the labelled smoke share?"""
    clips = later_days.assign(
        area=later_days[column], gated=later_days[column] * (later_days.p >= 0.5)
    )
    days = (
        clips.groupby(["view", "day"])
        .agg(n=("y", "size"), true=("y", "mean"), area=("area", "mean"), gated=("gated", "mean"))
        .query("n >= @min_clips")[["true", "area", "gated"]]
    )
    change = days - days.groupby("view").transform("mean")
    return {
        "view_days": len(days),
        "area_vs_true_share": rounded(spearmanr(days.true, days.area)[0]),
        "area_when_detector_says_smoke": rounded(spearmanr(days.true, days.gated)[0]),
        "change_inside_view": rounded(change.true.corr(change.area)),
        "change_inside_view_with_detector": rounded(change.true.corr(change.gated)),
    }


def main():
    report, runs = {}, []
    for path in sorted(OUTLINE.glob("outline_*.json")):
        row, cameras = evaluate_run(path)
        runs.append(row)
        report[f"{row['run']}_cameras"] = cameras
    report["runs"] = runs
    print(pd.DataFrame(runs).drop(columns=["smoke_range", "thick_range"]).to_string(index=False))

    labels = load_labels()[["name", "y", "view", "day"]]
    detector = load_predictions("r2plus1d_s3")[["name", "p"]]
    for path in sorted(OUTLINE.glob("rise_*.csv")):
        areas = labels.merge(pd.read_csv(path), on="name")
        later_days = areas.merge(detector, on="name")
        report[path.stem] = agreement_with_labels(areas, later_days)
        print(f"\n{path.stem}, detector AUC {roc_auc_score(later_days.y, later_days.p):.3f}")
        print(pd.DataFrame(report[path.stem]).to_string(index=False))
        for column in ("area_360", "area_544"):
            report[f"{path.stem}_daily_{column}"] = daily_agreement(later_days, column)
    save_json("outline.json", report)


if __name__ == "__main__":
    main()
