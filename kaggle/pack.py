"""Pack the scripts of a job into one file, because a Kaggle kernel can only have one.

Usage: python kaggle/pack.py {days,evidence} [--push]
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
JOBS = {
    "days": ["detector/train_rise.py", "days/score_days.py"],
    "evidence": ["evidence/make_evidence.py"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", choices=JOBS)
    parser.add_argument("--push", action="store_true", help="send the kernel to Kaggle")
    args = parser.parse_args()

    lines = ["import subprocess", "import sys", "from pathlib import Path", ""]
    paths = [HERE / script for script in JOBS[args.job]]
    for path in paths:
        source = path.read_text(encoding="utf-8")
        lines.append(f"Path({path.name!r}).write_text({source!r}, encoding='utf-8')")
    lines.append(f"subprocess.run([sys.executable, {paths[-1].name!r}], check=True)\n")
    (HERE / args.job / "kernel.py").write_text("\n".join(lines), encoding="utf-8")

    if args.push:
        push = ["-m", "kaggle.cli", "kernels", "push", "-p", str(HERE / args.job)]
        subprocess.run([sys.executable, *push], check=True)


if __name__ == "__main__":
    main()
