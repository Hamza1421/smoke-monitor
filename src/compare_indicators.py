"""Which number should stand for the smoke in a clip? Written to results/indicators.json.

share: 1 if the detector score is 0.5 or more
score: the detector score itself
area:  part of the picture inside the smoke outline
gated: the area, counted only when the detector sees smoke

All four are tested against the RISE labels. Each view is scored by a detector that never trained
on it.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import OUTLINE, VIEW_SPLITS, auc_within_views, load_predictions, save_json

INDICATORS = ["share", "score", "area", "gated"]
MIN_CLIPS = 15


def load_clips():
    clips = pd.concat([load_predictions(f"r2plus1d_{split}") for split in VIEW_SPLITS])
    clips = clips[clips.view.str.startswith("0-")]
    area = pd.read_csv(OUTLINE / "rise_unet_camera_0.csv").set_index("name").area_360
    smoke = clips.p >= 0.5
    clips = clips.assign(area=clips.name.map(area))
    return clips.assign(share=smoke * 1.0, score=clips.p, gated=clips.area * smoke)


def threshold_errors(clips):
    """Daily error in points when the share is counted from different thresholds."""
    clips = clips[clips.groupby(["view", "day"]).y.transform("size") >= MIN_CLIPS]
    keys = [clips.view, clips.day]
    true = clips.y.groupby(keys).mean() * 100
    options = {str(t): (clips.p >= t) * 1.0 for t in (0.3, 0.4, 0.5, 0.6, 0.7)}
    options["mean score"] = clips.p
    report = {}
    for name, values in options.items():
        error = values.groupby(keys).mean() * 100 - true
        report[name] = {
            "mean_error": round(float(error.abs().mean()), 1),
            "bias": round(float(error.mean()), 1),
            "worst": round(float(error.abs().max())),
        }
    return report


def calibration(clips):
    """How often is there smoke among clips with a similar score?"""
    edges = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1]
    bins = pd.cut(clips.p, edges, include_lowest=True, labels=False)
    return [
        {
            "score": f"{edges[i]:.1f} to {edges[i + 1]:.1f}",
            "clips": len(group),
            "mean_score": round(float(group.p.mean()), 2),
            "really_smoke": round(float(group.y.mean()), 2),
        }
        for i, group in clips.groupby(bins)
    ]


def gain_from_area(days, change):
    """Leave-one-day-out error of a linear fit, with and without the area as a second input."""
    inputs = change[["share", "gated", "area"]]
    inputs = inputs / inputs.std()
    report = {}
    for extra in ("gated", "area"):
        errors = []
        for columns in (["share"], ["share", extra]):
            predicted = np.zeros(len(days))
            for day in days.day.unique():
                train = (days.day != day).to_numpy()
                fit = np.linalg.lstsq(inputs.loc[train, columns], change.y[train], rcond=None)[0]
                predicted[~train] = inputs.loc[~train, columns] @ fit
            errors.append(round(float(np.abs(predicted - change.y).mean() * 100), 2))
        report[extra] = {"error_share_only": errors[0], "error_with_area": errors[1]}
    return report


def main():
    clips = load_clips()
    columns = ["y", *INDICATORS]
    days = clips.groupby(["view", "day"])[columns].mean()
    days = days[clips.groupby(["view", "day"]).size() >= MIN_CLIPS].reset_index()
    change = days[columns] - days.groupby("view")[columns].transform("mean")

    report = {}
    for name in INDICATORS:
        within, worst, _ = auc_within_views(clips, name)
        report[name] = {
            "auc": round(roc_auc_score(clips.y, clips[name]), 3),
            "auc_inside_view": round(within, 3),
            "worst_view": round(worst, 3),
            "daily_corr": round(days.y.corr(days[name]), 3),
            "daily_corr_inside_view": round(change.y.corr(change[name]), 3),
        }
    print(f"{len(clips)} labelled clips, {len(days)} view-days")
    print(pd.DataFrame(report).T.to_string())

    smoky, clean = clips[clips.y == 1], clips[clips.y == 0]
    report["area_when_smoky"] = {
        str(q): round(float(smoky.area.quantile(q)) * 100, 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
    }
    report["smoky_clips_with_no_area"] = round(float((smoky.area == 0).mean()), 3)
    report["clean_clips_with_area"] = round(float((clean.area > 0).mean()), 3)
    report["area_score_rank_corr_smoky"] = round(smoky.area.corr(smoky.p, method="spearman"), 3)
    report["line"] = threshold_errors(clips)
    report["calibration"] = calibration(clips)
    report["daily_error_points"] = gain_from_area(days, change)
    save_json("indicators.json", report)


if __name__ == "__main__":
    main()
