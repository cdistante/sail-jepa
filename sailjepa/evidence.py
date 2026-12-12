"""Recompute selected paper results from the normalized supplement."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import median

from .assets import sha256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_tables(evidence):
    manifest = json.loads((evidence / 'evidence.json').read_text(encoding='utf-8'))
    require(manifest['schema_version'] == 1, 'Expected version 1 of the normalized evidence')
    result = {}
    for name, metadata in manifest['files'].items():
        path = evidence / name
        require(Path(name).name == name and path.suffix == '.csv', f'Invalid evidence table path: {name}')
        require(sha256(path) == metadata['sha256'], f'Evidence digest differs: {name}')
        with path.open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows) == metadata['rows'], f'Evidence row count differs: {name}')
        result[name] = rows
    return manifest, result


def index(rows, columns):
    result = {tuple(row[column] for column in columns): row for row in rows}
    require(len(result) == len(rows), f'Duplicate treatment in columns {columns}')
    return result


def count_cases(rows):
    return dict(cases=len(rows), completed=sum(row['terminal'] == 'completed' for row in rows),
                targets=sum(int(row['target_waypoints']) for row in rows),
                arrivals=sum(int(row['reached_waypoints']) for row in rows),
                outcomes=dict(Counter(row['terminal'] for row in rows)))


def check_arrival_table(matrix, factorial, rows):
    cases = {('matrix', *key, ''): row for key, row in matrix.items()}
    cases.update({('factorial', row['variant'], route, row['arm'], cell): row
                  for (route, cell), row in factorial.items()})
    arrivals = defaultdict(list)
    for row in rows:
        key = tuple(row[column] for column in ('study', 'variant', 'route_id', 'arm', 'cell'))
        require(key in cases, f'Arrival refers to an unknown case: {key}')
        arrivals[key].append(row)
    for key, case in cases.items():
        observed = sorted(arrivals[key], key=lambda row: int(row['waypoint_index']))
        reached, targets = int(case['reached_waypoints']), int(case['target_waypoints'])
        elapsed = float(case['elapsed_s'])
        require(0 <= reached <= targets and reached == len(observed)
                and (case['terminal'] == 'completed') == (reached == targets),
                f'Waypoint counts disagree for {key}')
        last_time = -1.
        for waypoint, row in enumerate(observed, 1):
            time = float(row['elapsed_s'])
            require(int(row['waypoint_index']) == waypoint and last_time <= time <= elapsed
                    and 0 <= float(row['distance_m']) <= 40.000001, f'Arrival order or radius differs for {key}')
            last_time = time


def check_matrix(matrix, declared):
    variants = {key[0] for key in matrix}
    arms = {key[2] for key in matrix}
    routes = {key[1] for key in matrix}
    require(len(variants) == 10 and len(routes) == 17 and arms == {'sail_jepa', 'calibrated_nmpc'}
            and len(matrix) == len(variants) * len(routes) * len(arms), 'Incomplete 17-route mission matrix')
    by_arm = {}
    for arm in sorted(arms):
        counts = count_cases([row for (_, _, name), row in matrix.items() if name == arm])
        target = declared['by_arm'][arm]
        comparison = ('audited_terminal_cases', 'completed', 'waypoint_targets', 'waypoint_arrivals', 'terminal_outcomes')
        require(tuple(counts.values()) == tuple(target[key] for key in comparison), f'Matrix summary differs for {arm}')
        by_arm[arm] = counts
    return routes, by_arm


def check_factorial(factorial, routes, declared):
    cells = {'j1_t1', 'j1_t0', 'j0_t1', 'j0_t0'}
    require(set(factorial) == {(route, cell) for route in routes for cell in cells},
            'Incomplete objective × trim factorial')
    by_cell = {}
    for cell in sorted(cells):
        rows = [factorial[route, cell] for route in sorted(routes)]
        counts = count_cases(rows)
        eligible = sum(int(row['eligible_fit_cycles']) for row in rows)
        zero_packed = sum(int(row['eligible_zero_packed_cycles']) for row in rows)
        target = declared['cells'][cell]
        compare = ('audited_terminal_cases', 'complete_routes', 'planned_targets', 'verified_arrivals', 'terminal_outcomes')
        require(tuple(counts.values()) == tuple(target[key] for key in compare)
                and eligible == target['eligible_fit_cycles'] and zero_packed == target['eligible_zero_packed_cycles'],
                f'Factorial summary differs for {cell}')
        objective, trim = ('on' if cell[1] == '1' else 'off'), ('on' if cell[4] == '1' else 'off')
        for row in rows:
            require(row['variant'] == declared['variant'] and row['learned_objective'] == objective
                    and row['heel_trim'] == trim, f'Treatment switches disagree for {cell}')
            zeros = int(row['eligible_zero_packed_cycles'])
            require(zeros == (int(row['eligible_fit_cycles']) if objective == 'off' else 0),
                    f'Applied-zero count disagrees with treatment for {cell}/{row["route_id"]}')
        by_cell[cell] = dict(counts, eligible_fit_cycles=eligible, eligible_zero_packed_cycles=zero_packed)
    return by_cell


def roll_summary(rows):
    clock = sum(float(row['objective_pair_clock_s']) for row in rows)
    square_integral = sum(float(row['objective_pair_roll_rms_roll_deg']) ** 2 * float(row['objective_pair_clock_s'])
                          for row in rows)
    return dict(peak_abs_roll_deg=max(float(row['objective_pair_roll_peak_abs_roll_deg']) for row in rows),
                rms_roll_deg=sqrt(square_integral / clock),
                time_above_10_deg_s=sum(float(row['objective_pair_roll_time_above_10_deg_s']) for row in rows),
                exposure_above_10_deg_seconds=sum(float(row['objective_pair_roll_exposure_above_10_deg_seconds'])
                                                 for row in rows))


def objective_contrasts(factorial, routes, declared):
    results = {}
    for trim in (0, 1):
        label = 'trim_on' if trim else 'trim_off'
        pairs = [(factorial[route, f'j1_t{trim}'], factorial[route, f'j0_t{trim}']) for route in sorted(routes)]
        paired = [(float(on['elapsed_s']), float(off['elapsed_s'])) for on, off in pairs
                  if on['terminal'] == off['terminal'] == 'completed']
        total_on, total_off = map(sum, zip(*paired))
        differences = [on - off for on, off in paired]
        on_roll, off_roll = (roll_summary(rows) for rows in zip(*pairs))
        target = declared['objective_contrasts'][label]
        difference_pct = (total_on - total_off) * 100 / total_off
        require(len(paired) == target['jointly_completed_verified_pairs']
                and total_on == target['total_time_s']['objective_on']
                and total_off == target['total_time_s']['objective_zero']
                and isclose(difference_pct, target['pooled_time_difference_pct'], abs_tol=1e-10),
                f'Travel-time contrast differs for {label}')
        for group, values in (('objective_on', on_roll), ('objective_zero', off_roll)):
            for name, value in values.items():
                require(isfinite(value) and isclose(value, target['common_clock_roll'][group][name], rel_tol=1e-9, abs_tol=1e-10),
                        f'Matched-clock {name} differs for {label}/{group}')
        results[label] = dict(jointly_completed=len(paired), objective_on_seconds=total_on,
                              objective_off_seconds=total_off, pooled_time_difference_pct=difference_pct,
                              median_route_time_difference_seconds=median(differences),
                              matched_clock_roll_objective_on=on_roll, matched_clock_roll_objective_off=off_roll)
    return results


def analyze(evidence):
    manifest, tables = read_tables(evidence)
    matrix = index(tables['matrix_cases.csv'], ('variant', 'route_id', 'arm'))
    factorial = index(tables['factorial_cases.csv'], ('route_id', 'cell'))
    routes, matrix_summary = check_matrix(matrix, manifest['matrix'])
    factorial_summary = check_factorial(factorial, routes, manifest['factorial'])
    check_arrival_table(matrix, factorial, tables['waypoint_arrivals.csv'])
    return dict(ok=True, scope='normalized evidence, without raw replay or trajectory re-audit',
                route_count=len(routes), verified_tables=len(tables), ordered_arrivals=len(tables['waypoint_arrivals.csv']),
                matrix=matrix_summary, factorial=factorial_summary,
                objective_contrasts=objective_contrasts(factorial, routes, manifest['factorial']))
