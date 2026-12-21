"""Plot the audited route-level effect of physical trim under weaker wind."""

import argparse
import csv
import hashlib
import json
from math import fsum, isclose, isfinite
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


ROUTES = {
    'costiera': 'Costiera',
    'naples_8_8nm_round_trip': 'Naples round trip',
    'naples_survey_12': 'Naples survey 12',
    'naples_v2_return': 'Naples return',
    'offshore_final_spokes': 'Offshore final star',
    'offshore_train_spokes': 'Offshore training star',
    'offshore_validation_spokes': 'Offshore validation star',
    'opencpn_001_003_test': 'OpenCPN 001-003',
    'opencpn_001_004_test': 'OpenCPN 001-004',
    'otranto_001_002_test': 'Otranto 001-002',
    'otranto_short_001_003_loop': 'Otranto 001–003 loop',
    'otranto_short_test_loop': 'Otranto short loop',
    'otranto_survey_12': 'Otranto survey 12',
    'otranto_v2_return': 'Otranto return',
    'rotta_corfu_nord': 'Corfu North',
    'small_route': 'Small route',
    'taranto': 'Taranto',
}
CELLS = ('j0_t0', 'j0_t1', 'j1_t0', 'j1_t1')
CLOCK = 'common_clock_s'
HEEL = 'common_roll_time_above_10_deg_s'
DURATION = 'elapsed_s'
COLORS = ('#136675', '#965014')
MARKERS = ('o', 's')
INK = '#223343'
GREY = '#53636d'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audited_csv(evidence, manifest, filename):
    path = evidence / filename
    expected = manifest['files'][filename]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected['sha256'], f'Digest mismatch for {filename}')
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == expected['rows'], f'Row count mismatch for {filename}')
    return rows


def load(evidence):
    manifest = json.loads((evidence / 'evidence.json').read_text(encoding='utf-8'))
    require(manifest['schema_version'] == 1, 'Expected schema version 1 of the compact audit')
    source = audited_csv(evidence, manifest, 'factorial_cases.csv')
    contrasts = audited_csv(evidence, manifest, 'factorial_route_contrasts.csv')
    rows = {(row['route_id'], row['cell']): row for row in source}
    routes = {row['route_id']: row for row in contrasts}
    require(len(rows) == len(source) == 68 and set(rows) == {(route, cell) for route in ROUTES for cell in CELLS},
            'Expected the complete 17-route, four-cell factorial')
    require(len(routes) == len(contrasts) == 17 and set(routes) == ROUTES.keys(), 'Expected 17 audited contrasts')
    require(all(row['variant'] == 'weather_minus' for row in source), 'Expected only the weather-minus scenario')
    summary = manifest['factorial']['factorial']
    require(summary['verified_four_cell_routes'] == 17 and not summary['attribution_issue_routes'],
            'Expected every route to pass the factorial verification')

    durations, heel, complete = {}, {}, set()
    clocks = []
    for route, contrast in routes.items():
        group = [rows[route, cell] for cell in CELLS]
        clock = min(float(row[DURATION]) for row in group)
        require(contrast['verified_prefixes'] == 'True' and float(contrast[CLOCK]) == clock
                and len({row['route_sha256'] for row in group}) == 1,
                f'Common-clock or route identity mismatch for {route}')
        clocks.append(clock)
        if all(row['terminal'] == 'completed' for row in group):
            complete.add(route)
        require((contrast['all_four_completed'] == 'True') == (route in complete),
                f'Completion contrast mismatch for {route}')
        for cell, row in zip(CELLS, group):
            key = route, cell
            durations[key] = float(row[DURATION])
            heel[key] = float(row[HEEL])
            objective = 'on' if cell[1] == '1' else 'off'
            trim = 'on' if cell[4] == '1' else 'off'
            require(row['learned_objective'] == objective and row['heel_trim'] == trim,
                    f'Treatment switches disagree for {route}/{cell}')
            require(float(row[CLOCK]) == clock and isfinite(heel[key]) and 0 <= heel[key] <= clock,
                    f'Common-clock heel metric mismatch for {route}/{cell}')
            require(durations[key] == float(contrast[f'{cell}_time_s'])
                    and row['terminal'] == contrast[f'{cell}_terminal'],
                    f'Case and route contrast differ for {route}/{cell}')
    require(len(complete) == summary['all_four_completed_verified_routes'] == 15
            and fsum(clocks) == summary[CLOCK], 'Pooled four-cell population mismatch')

    heel_total = {cell: fsum(heel[route, cell] for route in ROUTES) for cell in CELLS}
    time_total = {cell: fsum(durations[route, cell] for route in complete) for cell in CELLS}
    for cell in CELLS:
        require(isclose(heel_total[cell], summary['pooled_roll'][cell]['time_above_10_deg_s'], abs_tol=1e-8),
                f'Sealed heel total differs for {cell}')
        require(time_total[cell] == summary['time_pool_s'][cell], f'Sealed completion-time total differs for {cell}')
    return rows, heel, durations, complete, heel_total, time_total, fsum(clocks)


def differences(values, route, scale):
    return [(values[route, f'j{cost}_t1'] - values[route, f'j{cost}_t0']) / scale for cost in (0, 1)]


def signed_tick(value, _):
    return '0' if value == 0 else f'{value:+g}'


def setup_axis(axis, count, limit, ticks, units):
    axis.set_ylim(count - .48, -.52)
    axis.set_yticks([])
    axis.set_xscale('symlog', linthresh=.1)
    axis.set_xlim(-limit, limit)
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(FuncFormatter(signed_tick))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_axisbelow(True)
    axis.grid(axis='x', color='#d7e0e6', linewidth=.58)
    for spine in ('top', 'right', 'left'):
        axis.spines[spine].set_visible(False)
    axis.spines['bottom'].set_color('#71828c')
    axis.tick_params(axis='x', colors=GREY, length=3, pad=4, labelsize=7.7)
    for row in range(count):
        if row % 2 == 0:
            axis.axhspan(row - .5, row + .5, facecolor='#f4f7f9', zorder=-1)
    axis.axvline(0, color='#8395a0', linewidth=.95, zorder=1)
    axis.set_xlabel(f'Trim on − off ({units})', color=INK, labelpad=4, fontsize=8.1)


def draw_points(axis, row, effects):
    for objective, value in enumerate(effects):
        color, marker = COLORS[objective], MARKERS[objective]
        y = row + (-.16 if objective == 0 else .16)
        if value:
            axis.plot([0, value], [y, y], color=color, alpha=.34, linewidth=.9, zorder=2)
        axis.scatter(value, y, marker=marker, s=15, facecolor=color if value else 'white',
                     edgecolor=color, linewidth=.95, zorder=3)


def render(output, rows, heel, durations, complete, heel_total, time_total, clock):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.unicode_minus': False})
    routes = sorted(ROUTES, key=ROUTES.get)
    fig = plt.figure(figsize=(5.31, 5.55), facecolor='white')
    heel_axis = fig.add_axes((.282, .161, .323, .645))
    time_axis = fig.add_axes((.654, .161, .323, .645))
    setup_axis(heel_axis, len(routes), 70, [-50, -1, 0, 1, 50], 'min')
    setup_axis(time_axis, len(routes), 45, [-30, -1, 0, 1, 30], 'h')

    for index, route in enumerate(routes):
        heel_axis.text(-.047, index, ROUTES[route], transform=heel_axis.get_yaxis_transform(),
                       ha='right', va='center', color=INK, fontsize=8.05, clip_on=False)
        draw_points(heel_axis, index, differences(heel, route, 60))
        if route in complete:
            draw_points(time_axis, index, differences(durations, route, 3600))
        else:
            time_axis.text(.5, index, 'N/A', transform=time_axis.get_yaxis_transform(),
                           ha='center', va='center', fontsize=8, color=GREY, zorder=4,
                           bbox={'facecolor': 'white', 'edgecolor': '#d7e0e6', 'boxstyle': 'round,pad=.23'})


    handles = [Line2D([], [], color=COLORS[j], marker=MARKERS[j], markersize=4.2, linewidth=1.1,
                      label='Learned cost '+('on' if j else 'off')) for j in (0, 1)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.50, 1.01), ncol=2,
               frameon=False, handletextpad=.45, columnspacing=2, fontsize=8.6, labelcolor=INK)
    for x,label in ((.444,'(a)  Heel above 10°'),(.815,'(b)  Passage time')):
        fig.text(x,.903,label,ha='center',fontsize=8.6,weight='bold',color=INK)
    for objective, color in enumerate(COLORS):
        y=.864-objective*.034
        off, on = f'j{objective}_t0', f'j{objective}_t1'
        fig.text(.444,y,f'{heel_total[off]/3600:.2f} to {heel_total[on]/3600:.2f} h total',
                 ha='center',color=color,fontsize=8.1)
        fig.text(.815,y,f'{(time_total[on]-time_total[off])/3600:+.2f} h total',
                 ha='center',color=color,fontsize=8.1)
    fig.text(.01,.053,'Open symbols indicate ties. N/A denotes an incomplete set of runs.',
             color=GREY,fontsize=8.1)
    fig.text(.01,.020,'Both axes use a symmetric log scale, linear between −0.1 and +0.1.',
             color=GREY,fontsize=8.1)
    fig.savefig(output, facecolor='white', metadata={'Title': 'Route-level effects of physical heel trim',
                'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=directory / 'supplement/evidence')
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    data = load(args.evidence)
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.output / 'trim-effects.pdf', *data)
    _, _, _, complete, heel, time, clock = data
    print(json.dumps(dict(route_count=len(ROUTES), all_four_completed=len(complete), common_clock_seconds=clock,
                          heel_hours={key: value / 3600 for key, value in heel.items()},
                          pooled_completion_change_hours=differences({('all', k): v for k, v in time.items()}, 'all', 3600)),
                     indent=2))


if __name__ == '__main__':
    main()
