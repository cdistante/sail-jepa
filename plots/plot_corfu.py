"""Regenerate the two submitted Corfu figures from the compact evidence."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "calibrated_nmpc": "Calibrated NMPC",
    "trim_on": "SAIL-JEPA, trim on",
    "trim_off": "SAIL-JEPA, trim off",
}
COLORS = {
    "calibrated_nmpc": "#28487d",
    "trim_on": "#007d70",
    "trim_off": "#a75612",
}
plt.rcParams.update({
    "font.size": 10,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def range_figure(rows, output):
    fig, axis = plt.subplots(figsize=(6.3, 3.2), layout="constrained")
    last_time = 0.0
    for arm, label in LABELS.items():
        series = [(float(row["elapsed_s"]) / 3600, float(row["waypoint_003_range_m"]) / 1000)
                  for row in rows if row["arm"] == arm]
        time, distance = zip(*series)
        minimum = min(series, key=lambda point: point[1])
        axis.plot(time, distance, color=COLORS[arm], label=label, linewidth=1.6)
        axis.scatter(*minimum, color="white", edgecolor=COLORS[arm], s=30, zorder=3)
        last_time = max(last_time, time[-1])
    axis.axvline(last_time, color="#5c6e7c", linestyle=":", linewidth=1)
    axis.set(xlabel="Time since mission start (simulated h)", ylabel="Distance to waypoint 003 (km)")
    axis.grid(axis="y", alpha=.22)
    axis.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(output / "corfu-range.pdf", facecolor="white")
    plt.close(fig)


def velocity_figure(rows, output):
    after = {row["arm"]: row for row in rows if row["window"] == "after_closest_approach"}
    fig, axis = plt.subplots(figsize=(6.3, 2.85), layout="constrained")
    points = range(len(LABELS))
    current = [float(after[key]["current_target_mps"]) for key in LABELS]
    water = [float(after[key]["water_target_mps"]) for key in LABELS]
    axis.bar(points, current, .57, color="#4474a6", label="Current")
    axis.bar(points, water, .57, bottom=current, color="#bd793d", label="Through-water motion")
    for x, arm in enumerate(LABELS):
        ground = float(after[arm]["ground_target_mps"])
        axis.annotate(f"{ground:+.3f}", (x, ground), xytext=(0, -4), textcoords="offset points",
                      ha="center", va="top", fontsize=9)
    axis.set(xticks=list(points), xticklabels=list(LABELS.values()), ylim=(-.093, .015),
             ylabel="Mean target VMG (m/s)")
    axis.axhline(0, color="#324c63", linewidth=.7)
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.09), fontsize=9)
    fig.savefig(output / "corfu-vmg.pdf", facecolor="white")
    plt.close(fig)


def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=directory / "supplement/evidence")
    parser.add_argument("--output", type=Path, default=directory / "overleaf")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    range_figure(read_table(args.evidence / "corfu_range.csv"), args.output)
    velocity_figure(read_table(args.evidence / "corfu_windows.csv"), args.output)


if __name__ == "__main__":
    main()
