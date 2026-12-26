"""Compare how often a camera view sees smoke with that view's own normal.

The measure is the smoke share: the percentage of a day's watched clips that contain smoke.
"""

import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats

SMOKE_THRESHOLD = 0.5
CLIP_MINUTES = 3

WATCH_HOURS = (8, 17)  # daylight all year round
TIME_ZONE = "America/New_York"
MIN_DETAIL = 4.0  # clips below this show fog or darkness
MIN_CLIPS = 20  # about one hour of clear footage

MIN_HISTORY_DAYS = 8
MIN_PERIOD_DAYS = 4
MARGIN = 15.0  # percentage points; the daily error of the model is about 7


def mark_clips(clips, min_detail=MIN_DETAIL, hours=WATCH_HOURS):
    """Add `blind` (no clear picture) and `used` (counts towards the smoke share) to each clip."""
    hour = pd.to_datetime(clips.t, unit="s", utc=True).dt.tz_convert(TIME_ZONE).dt.hour
    watched = hour.between(hours[0], hours[1] - 1) if hours else hour >= 0
    blind = clips.detail < min_detail
    return clips.assign(watched=watched, blind=blind, used=watched & ~blind)


def daily_share(clips):
    """One row per view and day, from clips prepared by `mark_clips`."""
    clips = clips.assign(
        smoke=(clips.p >= SMOKE_THRESHOLD) * 100.0, lost=clips.watched & clips.blind
    )
    lost = clips.groupby(["view", "day"]).agg(blind=("lost", "sum"))
    used = (
        clips[clips.used]
        .groupby(["view", "day"])
        .agg(
            clips=("smoke", "size"),
            share=("smoke", "mean"),
            labels=("y", "count"),
            people=("y", lambda y: 100 * y.mean()),
        )
    )
    days = lost.join(used).reset_index()
    days[["clips", "labels"]] = days[["clips", "labels"]].fillna(0).astype(int)
    days.loc[days.clips < MIN_CLIPS, "share"] = np.nan
    return days


def judge(share, history, margin=MARGIN):
    """Compare one day with the view's other days.

    "higher" means above the 90th percentile and at least `margin` points above the median.
    """
    history = np.asarray(history, float)
    history = history[~np.isnan(history)]
    if len(history) < MIN_HISTORY_DAYS or np.isnan(share):
        return {"status": "not enough days", "days": len(history)}

    median = np.median(history)
    low, high = np.percentile(history, [10, 90])
    if share > high and share - median >= margin:
        status = "higher"
    elif share < low and median - share >= margin:
        status = "lower"
    else:
        status = "usual"
    return {
        "status": status,
        "days": len(history),
        "normal": float(median),
        "low": float(low),
        "high": float(high),
        "rise": float(share - median),
    }


def permutation_p(before, after, max_splits=20000, samples=4000, seed=0):
    """Two-sided p-value for the difference in means. Exact when there are few enough splits."""
    values = np.concatenate([before, after])
    n, k = len(values), len(after)
    if math.comb(n, k) <= max_splits:
        sums = np.array([values[list(c)].sum() for c in itertools.combinations(range(n), k)])
    else:
        rng = np.random.default_rng(seed)
        sums = [rng.permutation(values)[:k].sum() for _ in range(samples)]
        sums = np.array(sums + [after.sum()])
    gaps = sums / k - (values.sum() - sums) / (n - k)
    observed = abs(after.mean() - before.mean())
    return float((np.abs(gaps) >= observed - 1e-9).mean())


def compare(before, after):
    """Compare the mean daily share of two periods.

    "more" or "less" needs p < 0.05 and a 95% interval (Welch) that excludes zero.
    """
    before, after = np.asarray(before, float), np.asarray(after, float)
    before, after = before[~np.isnan(before)], after[~np.isnan(after)]
    counts = {"before_days": len(before), "after_days": len(after)}
    if min(counts.values()) < MIN_PERIOD_DAYS:
        return {"verdict": "not enough days", **counts}

    change = after.mean() - before.mean()
    var_b, var_a = before.var(ddof=1) / len(before), after.var(ddof=1) / len(after)
    spread = var_b**2 / (len(before) - 1) + var_a**2 / (len(after) - 1)
    freedom = max((var_b + var_a) ** 2 / max(spread, 1e-12), 1)
    half_width = stats.t.ppf(0.975, freedom) * max(np.sqrt(var_b + var_a), 1e-9)
    p = permutation_p(before, after)

    verdict = "can't tell"
    if p < 0.05 and abs(change) > half_width:
        verdict = "more" if change > 0 else "less"
    return {
        "verdict": verdict,
        "change": float(change),
        "low": float(change - half_width),
        "high": float(change + half_width),
        "p": p,
        "before": float(before.mean()),
        "after": float(after.mean()),
        **counts,
    }
