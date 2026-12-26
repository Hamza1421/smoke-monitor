"""Join the clip scores with the RISE labels into results/scores.csv.gz.

Columns: name, view, day, t (start, epoch seconds), p (smoke score), bright, contrast, detail,
y (label, empty if the clip has none).
"""

import argparse
from pathlib import Path

import pandas as pd

from common import RESULTS, ROOT, load_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", type=Path, default=ROOT / "kaggle/days/output")
    parser.add_argument("--out", type=Path, default=RESULTS / "scores.csv.gz")
    args = parser.parse_args()

    clips = pd.concat([pd.read_csv(p) for p in sorted(args.scores.glob("days_s*.csv"))])
    # Clips of the other plants were scored by all five models.
    clips = clips.groupby("name", as_index=False).mean()

    parts = clips.name.str.split("-")
    clips.insert(1, "view", parts.str[:2].str.join("-"))
    clips.insert(2, "day", parts.str[2:5].str.join("-"))
    clips.insert(3, "t", parts.str[-2].astype(int))
    clips["y"] = clips.name.map(load_labels().set_index("name").y)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    clips.sort_values(["view", "t"]).round(6).to_csv(args.out, index=False)
    print(f"{len(clips)} clips, {clips.y.count()} labelled, {clips.view.nunique()} views")


if __name__ == "__main__":
    main()
