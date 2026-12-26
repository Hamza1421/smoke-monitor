"""Test the "smokier than its own normal" call against people's labels.

Reads results/scores.csv.gz, where each view is scored by a detector that never trained on it, and
writes results/alerts.json and results/view_days.csv.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

import normal
from common import OTHER_PLANTS, RESULTS, save_json

MIN_LABELS = 15  # per view and day
YEAR_END = "2018-12-31"
SUMMER_MONTHS = ("04", "05", "06", "07", "08", "09")
VIEW_DAY = ["view", "day"]


def labelled_days(clips):
    """Smoke share per view and day: model on all clips, model and people on the labelled ones."""
    labelled = clips[clips.used & clips.y.notna()]
    labelled = labelled.assign(people=labelled.y * 100, model=(labelled.p >= 0.5) * 100.0)
    by_people = labelled.groupby(VIEW_DAY).agg(
        labels=("y", "size"), people=("people", "mean"), same_clips=("model", "mean")
    )
    days = normal.daily_share(clips)[["view", "day", "share"]].join(by_people, on=VIEW_DAY)
    return days[days.labels >= MIN_LABELS].reset_index(drop=True), labelled


def agreement(days, column):
    error = days[column] - days.people
    both = days[["people", column]]
    change = both - both.groupby(days.view).transform("mean")
    return {
        "corr": round(days.people.corr(days[column]), 3),
        "corr_inside_camera": round(change.people.corr(change[column]), 3),
        "mean_abs_error": round(error.abs().mean(), 1),
        "bias": round(error.mean(), 1),
        "worst": round(error.abs().max(), 1),
        "within_10": round(float((error.abs() <= 10).mean()), 2),
    }


def plant_agreement(clips, labelled, min_labels=150):
    """The same comparison with all views of a day taken together."""
    days = labelled.groupby("day").agg(
        n=("y", "size"), people=("people", "mean"), model=("model", "mean")
    )
    used = clips[clips.used]
    days["model_all"] = ((used.p >= 0.5) * 100.0).groupby(used.day).mean()
    days = days[days.n >= min_labels]
    return {
        column: {
            "days": len(days),
            "corr": round(days.people.corr(days[column]), 3),
            "mean_abs_error": round((days.people - days[column]).abs().mean(), 1),
        }
        for column in ("model", "model_all")
    }


def alert_agreement(days, margin):
    """Make the same call from the model's share and from people's labels, and compare."""
    rows = []
    for _, view in days.groupby("view"):
        for i in view.index:
            others = view.drop(i)
            people = normal.judge(view.people[i], others.people, margin)
            model = normal.judge(view.share[i], others.share, margin)
            rows.append((people["status"], model["status"], people["rise"], model["rise"]))
    calls = pd.DataFrame(rows, columns=["people", "model", "rise_people", "rise"])

    expected, called = calls.people == "higher", calls.model == "higher"
    both = int((expected & called).sum())
    opposite = expected & (calls.model == "lower") | (calls.people == "lower") & called
    return {
        "camera_days": len(calls),
        "people_higher": int(expected.sum()),
        "model_higher": int(called.sum()),
        "both": both,
        "precision": round(both / max(called.sum(), 1), 2),
        "recall": round(both / max(expected.sum(), 1), 2),
        "opposite": int(opposite.sum()),
        "wrong_alarm_true_rise": sorted(calls.rise_people[called & ~expected].round()),
        "missed_model_rise": sorted(calls.rise[expected & ~called].round()),
        "auc": round(roc_auc_score(expected, calls.rise), 3),
    }


def alert_agreement_past_only(days):
    """As in live use: only earlier days count as normal."""
    calls = []
    for _, view in days.groupby("view"):
        people, model = view.people.to_numpy(), view.share.to_numpy()
        for i in range(normal.MIN_HISTORY_DAYS, len(view)):
            calls.append([normal.judge(s[i], s[:i])["status"] == "higher" for s in (people, model)])
    expected, called = np.array(calls).T
    return {
        "camera_days": len(calls),
        "people_higher": int(expected.sum()),
        "model_higher": int(called.sum()),
        "both": int((expected & called).sum()),
    }


def period_agreement(days):
    """Change from 2018 to 2019 per view, from the model and from people's labels."""
    rows = []
    for name, view in days.groupby("view"):
        early = view.day <= YEAR_END
        people = normal.compare(view.people[early], view.people[~early])
        model = normal.compare(view.share[early], view.share[~early])
        rows.append(
            {
                "view": name,
                "people": people["change"],
                "people_says": people["verdict"],
                "model": model["change"],
                "low": model["low"],
                "high": model["high"],
                "model_says": model["verdict"],
            }
        )
    table = pd.DataFrame(rows).round(2)
    print(table.to_string(index=False))
    return {
        "cameras": len(table),
        "corr": round(table.people.corr(table.model), 3),
        "mean_abs_error": round((table.people - table.model).abs().mean(), 1),
        "same_verdict": int((table.people_says == table.model_says).sum()),
        "people_inside_range": int(table.people.between(table.low, table.high).sum()),
    }


def detection_power(days, labelled, views, tries=1000):
    """Chance of noticing a rise: real days are resampled and smoke is added to the second half."""
    hit_rate = {
        label: labelled[labelled.y == label].groupby("view").model.mean()[views].to_numpy() / 100
        for label in (0, 1)
    }
    sensitivity = hit_rate[1] - hit_rate[0]
    table = days[days.view.isin(views)].pivot(
        index="day", columns="view", values=["share", "people"]
    )
    table = table.dropna(thresh=2 * (len(views) - 2))
    share, people = table["share"][views].to_numpy(), table["people"][views].to_numpy()

    rng, report = np.random.default_rng(0), []
    for where in ("one view", "whole plant"):
        for n in (7, 14, 30, 60):
            row = {"where": where, "days_each": n}
            for rise in (0, 10, 20, 30):
                before, after = [], []
                for _ in range(tries):
                    pick = [rng.integers(len(views))] if where == "one view" else slice(None)
                    drawn = rng.integers(len(table), size=2 * n)
                    sample = share[drawn][:, pick]
                    added = np.minimum(rise, 100 - people[drawn[n:]][:, pick]) * sensitivity[pick]
                    before.append(nanmean_rows(sample[:n]))
                    after.append(nanmean_rows(sample[n:] + added))
                test = stats.ttest_ind(after, before, axis=1, equal_var=False, nan_policy="omit")
                found = test.pvalue < 0.05
                row[f"plus_{rise}"] = round(float((found & (test.statistic > 0)).mean()), 2)
                if rise == 0:
                    row["false_less"] = round(float((found & (test.statistic < 0)).mean()), 2)
            report.append(row)
    return report


def nanmean_rows(values):
    """Row means that ignore gaps; a row with only gaps stays a gap."""
    known = ~np.isnan(values)
    with np.errstate(invalid="ignore"):
        return np.where(known, values, 0).sum(1) / known.sum(1)


def judge_all(shares):
    """Judge every view and day against the other days of the same view."""
    rows = []
    for view, row in shares.iterrows():
        for day, share in row.dropna().items():
            rows.append({"view": view, "day": day, "share": share})
            rows[-1] |= normal.judge(share, row.drop(day))
    return pd.DataFrame(rows)


def share_table(clips):
    return normal.daily_share(clips).pivot(index="view", columns="day", values="share")


def filter_effect(clips, shares, calls):
    """What the fixed hours and the fog filter change."""
    detail, hours = normal.MIN_DETAIL, normal.WATCH_HOURS
    options = {
        "both fixes": (detail, hours),
        "no blind clips only": (detail, None),
        "same hours only": (0, hours),
        "neither": (0, None),
    }
    base = calls.set_index(VIEW_DAY).status
    summer = shares.columns.str[5:7].isin(SUMMER_MONTHS)
    report = {}
    for name, (min_detail, watch_hours) in options.items():
        marked = normal.mark_clips(clips, min_detail, watch_hours)
        table = share_table(marked).reindex(index=shares.index, columns=shares.columns)
        status = judge_all(table).set_index(VIEW_DAY).status
        shared = status.index.intersection(base.index)
        days = labelled_days(marked)[0].dropna(subset="share")
        season = table.mean()
        report[name] = {
            "higher": int((status == "higher").sum()),
            "calls_changed": int((status[shared] != base[shared]).sum()),
            "summer_minus_winter": round(float(season[summer].mean() - season[~summer].mean()), 1),
            "view_days": len(days),
            "corr": round(days.people.corr(days.share), 3),
            "mean_abs_error": round((days.people - days.share).abs().mean(), 1),
        }
    return report


def main():
    clips = pd.read_csv(RESULTS / "scores.csv.gz")
    marked = normal.mark_clips(clips)
    report = {
        "clips": len(clips),
        "hours": normal.WATCH_HOURS,
        "blind_detail": normal.MIN_DETAIL,
        "used_clips": int(marked.used.sum()),
        "blind_clips": int(marked.blind.sum()),
    }
    clips = clips[~clips.view.isin(OTHER_PLANTS)]
    marked = marked[~marked.view.isin(OTHER_PLANTS)]

    days, labelled = labelled_days(marked)
    report["daily_same_clips"] = {
        "camera_days": len(days),
        "days": int(days.day.nunique()),
        **agreement(days, "same_clips"),
    }
    report["daily_all_clips"] = agreement(days, "share")
    report["plant_day"] = plant_agreement(marked, labelled)
    report["alert"] = {margin: alert_agreement(days, margin) for margin in (10, 15, 20)}
    report["alert_past_only"] = alert_agreement_past_only(days)
    report["before_after"] = period_agreement(days)

    by_view = days.groupby("view")
    typical = by_view.people.mean()
    busy = list(typical[typical.between(20, 80)].index)
    report["power"] = detection_power(days, labelled, busy)
    swing = by_view[["people", "share"]].std().loc[busy].mean()
    report["day_to_day_swing"] = {
        "people": round(float(swing.people), 1),
        "model": round(float(swing.share), 1),
    }

    shares = share_table(marked)
    calls = judge_all(shares)
    calls.round(2).to_csv(RESULTS / "view_days.csv", index=False)
    higher = calls[calls.status == "higher"]
    report["all_days"] = {
        "view_days": len(calls),
        "no_share": int(shares.isna().sum().sum()),
        **{k: int((calls.status == k).sum()) for k in ("higher", "usual", "lower")},
        "higher_by_day": higher.day.value_counts().to_dict(),
        "higher_by_view": higher.view.value_counts().to_dict(),
    }

    plant, early = shares.mean(), shares.columns <= YEAR_END
    summer = shares.columns.str[5:7].isin(SUMMER_MONTHS)
    report["plant_2018_2019"] = normal.compare(plant[early], plant[~early])
    report["views_2018_2019"] = {
        view: normal.compare(row[early], row[~early]) for view, row in shares.iterrows()
    }
    report["summer_minus_winter"] = normal.compare(plant[~summer], plant[summer])
    report["fixes"] = filter_effect(clips, shares, calls)

    print(f"\nDaily share, {len(days)} view-days: {report['daily_all_clips']}")
    print(f"Alerts against labels: {report['alert'][int(normal.MARGIN)]}")
    print(f"All days: {report['all_days']}")
    print(f"Whole plant, 2018 to 2019: {report['plant_2018_2019']}")
    print(pd.DataFrame(report["power"]).to_string(index=False))
    save_json("alerts.json", report)


if __name__ == "__main__":
    main()
