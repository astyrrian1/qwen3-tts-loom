#!/usr/bin/env python3
"""Judge a paired timing: is a change faster, with the same audio?

Give four manifest.json files of device_baseline.py in the order of the runs: main, change, change, main. Each run has
its own server. The rule, written before the first run:

- Comparable: all four runs passed, on the same device, with the same cases and rounds. The two runs of a version have the
  same inputs, and the versions differ only in program/.
- Kept: every case has the same PCM in all runs. In each case, every request of the change is faster than every request of
  main. The median times of all cases together fall by at least 2 %. No case's median time to first audio rises by more
  than 2 %.
- Not kept otherwise. The four runs are repeated, once, only if main's own times for a case lie further apart than 3 % of
  their median: then the machine was not calm.

Exit code: 0 kept, 1 not kept, 2 not comparable.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

LEAST_GAIN, MOST_DELAY, CALM = 0.02, 0.02, 0.03


def comparable(runs):
    """Raise ValueError if the four runs cannot be compared."""
    first = runs[0]
    if not all(run.get("passed") for run in runs):
        raise ValueError("a run did not pass")
    if any(run["device"] != first["device"] or [one["case"] for one in run["runs"]] != [one["case"] for one in first["runs"]]
           for run in runs):
        raise ValueError("the runs differ in device, cases or rounds")
    (old, new, new_again, old_again) = (run["inputs"] for run in runs)
    if old != old_again or new != new_again:
        raise ValueError("the two runs of a version have different inputs")
    different = [name for name in old.keys() | new.keys() if old.get(name) != new.get(name)]
    if not different or not all(name.startswith("program/") for name in different):
        raise ValueError(f"the versions must differ in program/ and nowhere else: {sorted(different)}")


def judge(runs):
    """One row per case, the gain over all cases, the reasons against the change, and whether the machine was calm."""
    comparable(runs)
    rows, reasons, calm, total = [], [], True, [0.0, 0.0]
    for name in dict.fromkeys(one["case"] for one in runs[0]["runs"]):
        old, new = ([one for run in version for one in run["runs"] if one["case"] == name]
                    for version in ((runs[0], runs[3]), (runs[1], runs[2])))
        if len({one["pcm_sha256"] for one in old + new}) != 1:
            reasons.append(f"{name}: other PCM")
        seconds, first = ([[one[key] for one in version] for version in (old, new)] for key in ("total_s", "ttfa_s"))
        if max(seconds[1]) >= min(seconds[0]):
            reasons.append(f"{name}: not every request is faster than each of main")
        if median(first[1]) > (1 + MOST_DELAY) * median(first[0]):
            reasons.append(f"{name}: the first audio comes later")
        calm = calm and max(seconds[0]) - min(seconds[0]) <= CALM * median(seconds[0])
        total = [total[0] + median(seconds[0]), total[1] + median(seconds[1])]
        rows.append((name, old[0]["audio_seconds"], seconds, first))
    gain = 1 - total[1] / total[0]
    if gain < LEAST_GAIN:
        reasons.append(f"all cases together: {100 * gain:.1f} % less time, {100 * LEAST_GAIN:.0f} % needed")
    return rows, gain, reasons, calm


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifests", type=Path, nargs=4, metavar="MANIFEST", help="main, change, change, main")
    args = parser.parse_args()
    try:
        rows, gain, reasons, calm = judge([json.loads(path.read_text()) for path in args.manifests])
    except ValueError as error:
        print(f"NOT COMPARABLE: {error}")
        return 2
    print(f"{'case':8} {'audio':>7}   {'main: seconds':22} {'change: seconds':22} {'less':>6}   first audio, ms")
    for name, audio, seconds, first in rows:
        spans = [f"{median(times):.3f} ({min(times):.3f}-{max(times):.3f})" for times in seconds]
        print(f"{name:8} {audio:5.2f} s   {spans[0]:22} {spans[1]:22} "
              f"{100 * (1 - median(seconds[1]) / median(seconds[0])):5.1f}%   "
              f"{1000 * median(first[0]):.0f} -> {1000 * median(first[1]):.0f}")
    print(f"all cases together: {100 * gain:.1f} % less time. Main was {'calm' if calm else 'NOT CALM'}.")
    print("KEPT" if not reasons else "NOT KEPT: " + "; ".join(reasons))
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
