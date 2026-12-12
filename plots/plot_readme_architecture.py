"""Draw the evaluated Final SAIL-JEPA controller for the GitHub overview."""

import argparse
from math import cos, sin
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


WIDTH, HEIGHT = 720, 1482
NAVY = '#081a2b'
PANEL = '#102a3f'
PANEL_STRONG = '#103b4c'
INK = '#f2fbff'
SUBTITLE = '#c2d8e6'
MUTED = '#9bbacc'
BORDER = '#32576e'
CYAN = '#68e2e8'
BLUE = '#a0ccff'
MINT = '#97e5c4'
AMBER = '#ffd792'


def text(ax, x, y, label, size, *, color=INK, bold=False, align='left'):
    # Drawing units are 100 per inch. Matplotlib font sizes are in points.
    ax.text(x, y, label, fontsize=size * .72, color=color, weight='bold' if bold else 'normal',
            va='center', ha=align, zorder=5)


def panel(ax, x, y, width, height, *, fill=PANEL, edge=BORDER, radius=18):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=f'round,pad=0,rounding_size={radius}',
                               facecolor=fill, edgecolor=edge, linewidth=.9, zorder=2))


def arrow(ax, start, end, *, color=CYAN, dashed=False, size=11):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', shrinkA=0, shrinkB=0,
                                 mutation_scale=size, linewidth=1.25, color=color,
                                 linestyle='--' if dashed else '-', zorder=4))


def line(ax, points, *, color=BORDER, width=1., dashed=False):
    x, y = zip(*points)
    ax.plot(x, y, color=color, linewidth=width, linestyle='--' if dashed else '-',
            solid_capstyle='round', zorder=3)


def mix(base, accent, fraction):
    return tuple(a + (b - a) * fraction for a, b in zip(to_rgb(base), to_rgb(accent)))


def field_value(kind, row, column):
    """Illustrative values with recognizable vector, wave and mask textures."""
    if kind == 'wind':
        return (sin(row * .80 + column * .67) + 1) / 2
    if kind == 'current':
        return (cos(row * .74 - column * .54) + 1) / 2
    if kind == 'waves':
        return (sin(row * 1.20 + column * .48 + cos(column * .8)) + 1) / 2
    return .9 if row + column > 3 or column < 2 else .15


def map_layer(ax, x, y, name, color):
    # An oblique square in the diagram, one layer per actual channel group.
    n = 9

    def point(a, b):
        return x + (a * 112 + b * 42) / n, y + b * 56 / n

    for row in range(n):
        for column in range(n):
            neighbors = [(column, row), (column + 1, row), (column + 1, row + 1), (column, row + 1)]
            vertices = [point(a, b) for a, b in neighbors]
            amount = .18 + .44 * field_value(name, row, column)
            ax.add_patch(Polygon(vertices, facecolor=mix('#16344b', color, amount),
                                 edgecolor=mix('#24495d', color, .30), linewidth=.25, zorder=3))
    outline = [point(a, b) for a, b in ((0, 0), (n, 0), (n, n), (0, n), (0, 0))]
    line(ax, outline, color=color, width=.9)
    front = [point(0, n), point(n, n)]
    edge = [*front, (front[1][0], front[1][1] + 6), (front[0][0], front[0][1] + 6)]
    ax.add_patch(Polygon(edge, facecolor=mix('#16344b', color, .31), edgecolor=color, linewidth=.7, zorder=3))


def draw(output):
    matplotlib.rcParams.update({'font.family': 'DejaVu Sans', 'svg.hashsalt': 'sail-jepa-final-runtime'})
    fig, ax = plt.subplots(figsize=(WIDTH / 100, HEIGHT / 100), facecolor=NAVY)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect='equal')
    ax.axis('off')

    text(ax, 39, 43, 'FINAL CONTROLLER', 19, color=CYAN, bold=True)
    text(ax, 37, 91, 'SAIL-JEPA', 49, bold=True)
    text(ax, 40, 139, 'Forecast-assisted Fossen 6-DOF NMPC', 25, color=SUBTITLE)

    # The low-level plant feeds the next observation. This path is independent of the learned cost.
    line(ax, ((357, 1382), (357, 1400), (18, 1400), (18, 458)), color=MUTED, dashed=True)
    arrow(ax, (18, 458), (38, 458), color=MUTED, dashed=True, size=9)

    panel(ax, 38, 171, 644, 232)
    text(ax, 58, 203, 'Weather patch', 27, bold=True)
    text(ax, 479, 203, '9 × 9 × 9  ·  5 km grid', 19, color=SUBTITLE, align='center')
    for name, color, y in (('mask', '#c4e6f4', 304), ('waves', BLUE, 280),
                           ('current', MINT, 256), ('wind', CYAN, 232)):
        map_layer(ax, 63, y, name, color)
    for y, title, detail, color in (
        (251, 'Wind', 'east / north', CYAN),
        (286, 'Surface current', 'east / north', MINT),
        (321, 'Waves', 'Hs / Tp / direction', BLUE),
        (356, 'Availability', 'validity channel', '#c4e6f4'),
    ):
        ax.scatter([258], [y], s=26, color=color, zorder=5, linewidths=0)
        text(ax, 276, y, title, 22, bold=True)
        text(ax, 480, y, detail, 18, color=SUBTITLE)

    panel(ax, 38, 419, 310, 118)
    text(ax, 55, 450, 'Causal telemetry', 24, bold=True)
    text(ax, 55, 484, '16 samples over 75 s', 20, color=SUBTITLE)
    text(ax, 55, 511, 'Motion, wind and actions', 20, color=SUBTITLE)
    panel(ax, 372, 419, 310, 118)
    text(ax, 389, 450, 'Chart patch', 24, bold=True)
    text(ax, 389, 484, '9 × 9 × 3  ·  250 m grid', 20, color=SUBTITLE)
    text(ax, 389, 511, 'Depth, shore, unsafe mask', 20, color=SUBTITLE)

    # Weather uses the central gutter. The adjacent modality cards join the same fused input.
    line(ax, ((360, 403), (360, 537)), color=CYAN, width=1.15)
    line(ax, ((193, 537), (193, 552), (527, 552), (527, 537)), color=CYAN, width=1.15)
    arrow(ax, (360, 537), (360, 570))
    panel(ax, 38, 570, 644, 166, fill=PANEL_STRONG, edge=CYAN)
    text(ax, 57, 601, '128-D fused state', 26, bold=True)
    text(ax, 57, 630, 'Causal CNN–GRU telemetry  ·  2-D CNN maps', 20, color=SUBTITLE)
    text(ax, 57, 665, 'Action-conditioned Gaussian forecast', 26, bold=True)
    text(ax, 57, 692, 'Screened 3 × 3 rudder/flap candidates  ·  20 s', 20, color=SUBTITLE)
    text(ax, 57, 718, 'Physical readout  ·  13 features + marginal spread', 20, color=SUBTITLE)

    arrow(ax, (360, 736), (360, 759))
    panel(ax, 38, 759, 644, 175, fill=PANEL_STRONG, edge=CYAN)
    text(ax, 57, 790, 'Learned objective term', 26, bold=True)
    text(ax, 57, 824, 'Bounded PSD quadratic fit  ·  six coefficients', 20, color=SUBTITLE)
    text(ax, 57, 852, 'Progress, motion, uncertainty and sailing efficiency', 19, color=SUBTITLE)
    for x, label in ((57, 'ON   Fitted coefficients'), (371, 'OFF   Six exact zeros')):
        panel(ax, x, 875, 282, 38, fill='#163c4c', edge='#4e8897', radius=8)
        text(ax, x + 141, 894, label, 19, color=CYAN, bold=True, align='center')

    # The common guide has its own path into the physical optimizer.
    arrow(ax, (498, 934), (498, 960))
    panel(ax, 38, 960, 247, 158)
    text(ax, 55, 991, 'Common guide', 24, bold=True)
    text(ax, 55, 1026, 'Ordered waypoints', 20, color=SUBTITLE)
    text(ax, 55, 1055, 'Polar tacking', 20, color=SUBTITLE)
    text(ax, 55, 1084, 'Chart and coverage', 20, color=SUBTITLE)
    arrow(ax, (285, 1039), (309, 1039), color=BLUE, size=10)
    panel(ax, 309, 960, 373, 158, edge='#6898c3')
    text(ax, 326, 991, 'Calibrated NMPC', 25, bold=True)
    text(ax, 326, 1026, '20 s Fossen 6-DOF predictor', 20, color=SUBTITLE)
    text(ax, 326, 1055, 'Grid seed  ·  IPOPT ≤ 20 iterations', 19, color=SUBTITLE)
    text(ax, 326, 1084, 'Verify feasibility and the grid cost', 19, color=SUBTITLE)

    arrow(ax, (498, 1118), (498, 1143), color=BLUE)
    panel(ax, 38, 1143, 644, 122, fill='#2c2d31', edge='#b18b5c')
    text(ax, 57, 1176, 'Guarded physical heel trim', 26, color=AMBER, bold=True)
    text(ax, 57, 1210, 'Optional post-solve flap trim above 10° predicted heel', 21, color=INK)
    text(ax, 57, 1241, 'Up to 5% loss of positive predicted progress', 20, color=SUBTITLE)

    arrow(ax, (357, 1265), (357, 1290), color=BLUE)
    panel(ax, 38, 1290, 644, 92)
    text(ax, 57, 1320, 'Rudder and flap → Fossen 6-DOF plant', 25, bold=True)
    text(ax, 57, 1353, 'Executed state feedback every 5 s', 20, color=SUBTITLE)

    text(ax, 39, 1431, 'Tactical head outside Final runtime  ·  AIS masked in replay', 19, color=MUTED)
    text(ax, 39, 1459, 'Illustrative maps show the evaluated weather channel groups.', 18, color=MUTED)

    fig.savefig(output / 'sail-jepa-runtime.png', dpi=200, facecolor=NAVY,
                metadata={'Title': 'SAIL-JEPA evaluated runtime architecture'})
    fig.savefig(output / 'sail-jepa-runtime.svg', facecolor=NAVY,
                metadata={'Title': 'SAIL-JEPA evaluated runtime architecture', 'Date': None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'assets')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    draw(args.output)


if __name__ == '__main__':
    main()
