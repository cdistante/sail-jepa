"""Render the study's runtime dataflow as vector artwork."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "overleaf")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(8.8, 3.32))
    fig.subplots_adjust(left=.01, right=.99, top=.97, bottom=.08)
    ax.set(xlim=(0, 10.1), ylim=(0, 4))
    ax.axis("off")
    dark, blue, teal, amber = "#192937", "#356389", "#247769", "#92541d"
    pale = {blue: "#eef5fa", teal: "#ebf5f2", amber: "#fbf3e8", dark: "#f1f3f5"}

    def box(x, y, w, heading, detail, color, h=.91, stack=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.09",
                                   facecolor=pale[color], edgecolor=color, linewidth=1.05))
        tx = x + w / 2 + (.17 if stack else 0)
        ax.text(tx, y + h * .69, heading, ha="center", va="center", fontsize=10, color=dark, weight="bold")
        ax.text(tx, y + h * .33, detail, ha="center", va="center", fontsize=8.4, color=dark, linespacing=1.2)
        if stack:
            for index in reversed(range(3)):
                ax.add_patch(Rectangle((x+.10+.045*index, y+.27+.065*index), .23, .21,
                                       linewidth=.65, edgecolor=color, facecolor=pale[color]))

    def arrow(*coords, color=dark, dashed=False):
        for start, end in zip(coords[:-2], coords[1:-1]):
            ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=1.0, ls="--" if dashed else "-")
        ax.add_patch(FancyArrowPatch(coords[-2], coords[-1], color=color, arrowstyle="-|>", mutation_scale=10,
                                    lw=1.0, linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))

    box(.08, 2.98, 2.30, "Telemetry and actions", "75 s causal history", blue)
    box(.08, 1.77, 2.30, "Environmental grids", "Wind, current, waves\nand bathymetry", blue, stack=True)
    box(2.84, 2.60, 2.25, "SAIL-JEPA", "Candidate-conditioned\n20 s forecasts", teal)
    box(5.55, 2.60, 2.35, "Learned cost", "Chart-screened fit\nand validity gates", teal)
    box(.08, .42, 2.30, "Common guide", "Waypoint, polar, chart", blue)
    box(2.84, .42, 2.25, "Calibrated NMPC", "Grid warm start\nand 20-iteration IPOPT", dark)
    box(5.55, .42, 2.35, "Physical heel trim", "Optional post-solve\nflap adjustment", amber)
    box(8.35, .42, 1.65, "6-DOF plant", "Rudder and flap\nactuation", dark)

    arrow((2.38, 3.44), (2.60, 3.44), (2.60, 3.24), (2.84, 3.24), color=blue)
    arrow((2.38, 2.22), (2.60, 2.22), (2.60, 2.86), (2.84, 2.86), color=blue)
    arrow((5.09, 3.05), (5.55, 3.05), color=teal)
    arrow((6.72, 2.60), (6.72, 1.89), (3.97, 1.89), (3.97, 1.33), color=teal)
    ax.text(5.32, 1.99, "Pack fitted coefficients or exact zeros", fontsize=8.4, ha="center", color=teal)
    for left, right in ((2.38, 2.84), (5.09, 5.55), (7.90, 8.35)):
        arrow((left, .87), (right, .87))
    arrow((9.18, .42), (9.18, .17), (.03, .17), (.03, 3.43), (.08, 3.43), color=blue, dashed=True)
    ax.text(4.95, .04, "Executed state feedback", fontsize=8.4, ha="center", color=blue)
    fig.savefig(args.output / "architecture.pdf", facecolor="white")


if __name__ == "__main__":
    main()
