"""Follow-up checks on the smoke detector, written to results/detector_checks.json.

- Is the gain over the photo models larger than the day-to-day variation?
- Does the model recognise smoke, or only the camera view?
- How close is the predicted daily smoke share to the labels?
- How well does it work at plants it was not trained on?
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import (
    OTHER_PLANTS,
    STEAM_VIEWS,
    VIEW_SPLITS,
    auc_within_views,
    f_score,
    load_labels,
    load_predictions,
    save_json,
)

PHOTO_MODELS = ("avgframes", "still")


def f_gain(video, photo, n=2000):
    """F(video) - F(photo) on the same clips, with a 95% interval from resampling whole days."""
    both = video.merge(photo[["name", "p"]], on="name", suffixes=("", "_photo"))
    days = [g[["y", "p", "p_photo"]].to_numpy() for _, g in both.groupby("day")]

    def gain(rows):
        smoke = rows[:, 0] > 0.5
        return f_score(smoke, rows[:, 1] >= 0.5) - f_score(smoke, rows[:, 2] >= 0.5)

    rng = np.random.default_rng(0)
    samples = [
        gain(np.concatenate([days[i] for i in rng.integers(len(days), size=len(days))]))
        for _ in range(n)
    ]
    return {
        "gain": round(gain(both[["y", "p", "p_photo"]].to_numpy()), 3),
        "range95": [round(float(q), 3) for q in np.percentile(samples, [2.5, 97.5])],
        "groups": len(days),
        "better_in": sum(gain(day) > 0 for day in days),
    }


def view_only_guess(train, test):
    """Score of a guess that only knows how often each view had smoke in training."""
    guess = test.view.map(train.groupby("view").y.mean())
    return {
        "train_clips": len(train),
        "f": round(f_score(test.y, guess >= 0.5), 3),
        "auc": round(roc_auc_score(test.y, guess), 3),
    }


def daily_error(test, min_clips=10):
    days = (
        test.assign(hit=test.p >= 0.5)
        .groupby(["view", "day"])
        .agg(n=("y", "size"), true=("y", "mean"), pred=("hit", "mean"))
        .query("n >= @min_clips")
    )
    error = days.pred - days.true
    shares = days[["true", "pred"]]
    change = shares - shares.groupby("view").transform("mean")
    return {
        "view_days": len(days),
        "corr": round(float(days.true.corr(days.pred)), 3),
        "mean_abs_error": round(float(error.abs().mean()), 3),
        "bias": round(float(error.mean()), 3),
        "within_10_points": round(float((error.abs() <= 0.1).mean()), 2),
        "worst": round(float(error.abs().max()), 2),
        "corr_change_inside_view": round(float(change.true.corr(change.pred)), 3),
    }


def main():
    report = {}
    for split in ("s3", "s0"):
        video = load_predictions(f"r2plus1d_{split}")
        for model in PHOTO_MODELS:
            photo = load_predictions(f"{model}_{split}")
            report[f"gain_{model}_{split}"] = f_gain(video, photo)
        for model in ("r2plus1d", *PHOTO_MODELS):
            mean, lowest, views = auc_within_views(load_predictions(f"{model}_{split}"), "p")
            report[f"within_{model}_{split}"] = {
                "views": views,
                "mean": round(mean, 3),
                "lowest": round(lowest, 3),
            }

    later_days = load_predictions("r2plus1d_s3")
    held_out = set(later_days.name) | set(load_predictions("r2plus1d_s3", "val").name)
    labels = load_labels()
    train = labels[~labels.name.isin(held_out)]
    report["camera_only_s3"] = view_only_guess(train, later_days)
    report["daily_s3"] = daily_error(later_days)

    # The view splits never train on the other plants, the split by date does.
    unseen = [load_predictions(f"r2plus1d_{split}") for split in VIEW_SPLITS]
    unseen = [table[table.view.isin(OTHER_PLANTS)] for table in unseen]
    scores = [round(f_score(table.y, table.p >= 0.5), 3) for table in unseen]
    average = pd.concat(unseen).groupby("name").agg(y=("y", "first"), p=("p", "mean"))
    report["other_plants"] = {
        "f": scores,
        "mean": round(float(np.mean(scores)), 3),
        "five_models_together": round(f_score(average.y, average.p >= 0.5), 3),
        "clips": len(average),
    }

    seen = later_days[later_days.view.isin(OTHER_PLANTS)]
    unseen = [table[table.name.isin(seen.name)] for table in unseen]
    without = [round(f_score(table.y, table.p >= 0.5), 3) for table in unseen]
    report["other_plant_training"] = {
        "clips": len(seen),
        "other_plant_training_clips": int(train.view.isin(OTHER_PLANTS).sum()),
        "with_f": round(f_score(seen.y, seen.p >= 0.5), 3),
        "without_f": without,
        "with_auc": round(roc_auc_score(seen.y, seen.p), 3),
        "without_auc": [round(roc_auc_score(table.y, table.p), 3) for table in unseen],
        "without_mean": round(float(np.mean(without)), 3),
    }

    steam = later_days[(later_days.y == 0) & later_days.view.isin(STEAM_VIEWS)]
    report["quiet_s3"] = {"clips": len(steam), "false_alarms": int((steam.p >= 0.5).sum())}

    for name, values in report.items():
        print(name, values)
    save_json("detector_checks.json", report)


if __name__ == "__main__":
    main()
