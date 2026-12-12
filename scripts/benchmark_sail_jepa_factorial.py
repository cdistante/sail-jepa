"""Cross the learned SAIL-JEPA objective and physical flap trim on all routes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import benchmark_sail_jepa_final as final
from scripts import benchmark_sail_jepa_trim_ablation as pair
from scripts import benchmark_sail_jepa_trim_all_routes as trim_all
from scripts.benchmark_greybox_routes import sha, write_json
from world import sail_jepa_nmpc_final as controls
from world.sail_jepa_nmpc_kernel import FORECAST_TERMS, PHYSICAL_PARAMS


ROOT = Path('runs/sail-jepa-factorial-20261212')
ON_REUSE = 'audited_objective_on_reuse'
OFF_FRESH = 'fresh_objective_off'
COEFFICIENTS = slice(PHYSICAL_PARAMS, PHYSICAL_PARAMS + len(FORECAST_TERMS))


class ZeroLearnedCostKernel(controls.GridFirstKernel):
    """Use the production solver with only its packed learned term removed."""

    applied_forecast_coefficients = None

    def pack_parameters(self, state, forcing, anchor, direction, previous, coefficients=None, *, command_bounds=None):
        params, lower, upper = super().pack_parameters(
            state, forcing, anchor, direction, previous, coefficients, command_bounds=command_bounds,
        )
        params[COEFFICIENTS] = 0.
        if coefficients is not None:
            self.applied_forecast_coefficients = params[COEFFICIENTS].tolist()
        return params, lower, upper


def run_episode(job, trim_enabled):
    class ObjectiveOffController(controls.FinalForecastIntegratedNMPC):
        def choose(self, *args, **kwargs):
            self.kernel.applied_forecast_coefficients = None
            decision = super().choose(*args, **kwargs)
            diag = self.last_diagnostics
            applied = self.kernel.applied_forecast_coefficients if diag['forecast_active'] else None
            if diag['forecast_active'] and (applied != [0.] * len(FORECAST_TERMS)
                                            or diag['learned_cost'] != 0. or diag['forecast_cost'] != 0.):
                raise RuntimeError('Objective-off solver did not apply an exactly zero forecast cost')
            diag.update(learned_cost_enabled=False, applied_forecast_coefficients=applied)
            return decision

    def make_kernel(directory):
        return ZeroLearnedCostKernel(directory, max_iter=controls.FINAL_MAX_ITER,
                                     accept_truncated=controls.FINAL_ACCEPT_TRUNCATED)

    with patch.multiple(controls, FinalForecastIntegratedNMPC=ObjectiveOffController, make_final_kernel=make_kernel):
        return pair.run_episode(job, trim_enabled)


@dataclass
class FactorialCase(trim_all.RoutePairCase):
    learned_cost_enabled: bool = False

    def status(self):
        return dict(super().status(), learned_cost_enabled=self.learned_cost_enabled)


def certify_objective_on(config, matrix):
    """Check every original trace against the independent audit and terminal ledger."""
    record, require = trim_all.file_record, trim_all.require
    study = trim_all.ROOT
    seals = {field: record(study / name) for field, name in (
        ('configuration', 'configuration.json'), ('pair_status', 'pair_status.json'), ('verification', 'verification.json'),
    )}
    old_config, ledger, audit = (final.read_json(Path(entry['path'])) for entry in seals.values())
    expected = len(config['routes']) * len(pair.CONDITIONS)
    require(old_config == config, 'Original suite configuration differs from the frozen Final scope')
    require(ledger['complete'] and ledger['finished'] == ledger['expected'] == expected
            and ledger['errors'] == 0 and audit['complete'] and audit['audited_terminal_cases'] == expected
            and not audit['audit_errors'], 'Original objective-on suite lacks a complete independent audit')
    provenance = audit['provenance']
    require(provenance['configuration'] == seals['configuration'] and provenance['registry'] == seals['pair_status']
            and provenance['final_matrix_protocol'] == config['matrix_protocol']
            and provenance['matrix_completion_gate'] == config['matrix_completion_gate'],
            'Original objective-on audit does not reference its current ledger and Final matrix')
    for path, digest in audit['audit_sources_sha256'].items():
        require(sha(Path(path)) == digest, f'Original audit source changed: {path}')

    rows = {row['route']: row for row in audit['routes']}
    registered = {(row['route'], row['condition']): row for row in ledger['cases']}
    require(set(rows) == set(config['routes']) and len(audit['routes']) == len(rows)
            and set(registered) == {(route, name) for route in rows for name in pair.CONDITIONS}
            and len(ledger['cases']) == len(registered), 'Original objective-on case inventory differs')

    protocols, case_seals, cases = {}, {}, {}
    offshore = config['offshore_reuse']['route']
    for route, row in rows.items():
        require(set(row['cases']) == set(pair.CONDITIONS) and not row['errors'], f'Incomplete original audit: {route}')
        route_seals = case_seals[route] = {}
        for condition, enabled in pair.CONDITIONS.items():
            audited, entry = row['cases'][condition], registered[route, condition]
            folder = Path(entry['folder'])
            expected_folder = Path(config['offshore_reuse']['arms'][condition]['folder']) if route == offshore else study / 'missions' / condition
            require(folder == expected_folder and entry['variant'] == pair.VARIANT and entry['arm'] == pair.ARM
                    and not entry.get('error'), f'Original objective-on ledger changed: {route} / {condition}')
            case = FactorialCase(pair.VARIANT, route, pair.ARM, folder, ON_REUSE,
                                 condition=condition, learned_cost_enabled=True)
            protocol_path = folder / 'protocol.json'
            if protocol_path not in protocols:
                protocol = final.read_json(protocol_path)
                frozen_routes = {key: value for key, value in matrix['routes'].items()
                                 if (key == offshore) == (route == offshore)}
                expected_matrix = dict(matrix, routes=frozen_routes, baseline={key: matrix['baseline'][key] for key in frozen_routes})
                require(all(protocol[field] == value for field, value in expected_matrix.items() if field != 'sources')
                        and all(protocol['sources'].get(key) == value for key, value in matrix['sources'].items()),
                        f'Original objective-on protocol differs from Final: {protocol_path}')
                for source in protocol['sources'].keys() - matrix['sources'].keys():
                    require(sha(Path(source)) == protocol['sources'][source], f'Original execution source changed: {source}')
                trim = protocol['trim_ablation']
                require(trim['enabled'] is enabled and trim['fresh_t0'] is True and trim['smoke'] is False
                        and trim['matrix_protocol'] == config['matrix_protocol']
                        and trim['matrix_completion_gate'] == config['matrix_completion_gate'],
                        f'Original trim execution policy changed: {protocol_path}')
                protocols[protocol_path] = record(protocol_path)
            protocol_seal = protocols[protocol_path]
            trace_seal = record(folder / f'{case.stem}.json.gz')
            summary = final.completed(case, protocol_seal['sha256'])
            require(audited['trace_path'] == trace_seal['path'] and audited['trace_sha256'] == trace_seal['sha256']
                    and audited['protocol_sha256'] == protocol_seal['sha256'] and summary == audited['summary'] == entry['summary']
                    and summary['terminal'] and summary['route_sha256'] == config['routes'][route]
                    and sha(folder / 'route_snapshot' / route) == config['routes'][route],
                    f'Original objective-on trace differs from its audit: {route} / {condition}')
            case.summary = summary
            cases[route, condition, True] = case
            route_seals[condition] = dict(folder=str(folder), protocol=protocol_seal, trace=trace_seal)

    require(all(record(Path(seal['path'])) == seal for seal in seals.values())
            and all(record(path) == seal for path, seal in protocols.items()),
            'Original objective-on audit or protocols changed during verification')
    return dict(study=str(study), **seals, cases=case_seals), cases


def validate_scope(smoke):
    trim_config, prior_shared, _, _ = trim_all.validate_scope()
    matrix = final.read_json(Path(trim_config['matrix_protocol']['path']))
    objective_on, reused = certify_objective_on(trim_config, matrix)
    runner = trim_all.file_record(Path(__file__).relative_to(Path.cwd()))
    routes = {route: digest for route, digest in trim_config['routes'].items()
              if not smoke or Path(route).stem == 'small route'}
    config = dict(kind='weather_minus_sail_jepa_factorial', variant=pair.VARIANT, routes=routes,
                  conditions=pair.CONDITIONS, controller=trim_config['controller'],
                  matrix_protocol=trim_config['matrix_protocol'], matrix_completion_gate=trim_config['matrix_completion_gate'],
                  objective_on=objective_on, runner=runner, smoke=smoke)
    shared = deepcopy(matrix)
    shared['routes'] = routes
    shared['baseline'] = {route: matrix['baseline'][route] for route in routes}
    shared['maximum_seconds'] = 200 if smoke else None
    pair_source = Path(pair.__file__).relative_to(Path.cwd())
    shared['sources'].update({str(pair_source): sha(pair_source), runner['path']: runner['sha256']})
    shared['trim_ablation'] = dict(prior_shared['trim_ablation'], smoke=smoke)
    shared['learned_cost_ablation'] = dict(
        enabled=False, fresh_t0=True, execution_policy='Keep all forecast fits and gates. Zero the six fitted terms only at parameter packing, including physical trim rescoring.',
        objective_on_verification=objective_on['verification'],
    )
    estimates = {route: max(reused[route, condition, True].summary['wall_seconds'] for condition in pair.CONDITIONS)
                 for route in routes}
    return config, shared, {key: case for key, case in reused.items() if key[0] in routes}, estimates


def write_status(output, cases, smoke):
    ordered = [case for _, case in sorted(cases.items())]
    finished = sum(case.summary is not None for case in ordered)
    errors = sum(case.error is not None for case in ordered)
    write_json(output / 'factorial_status.json', dict(
        expected=len(ordered), finished=finished, complete=finished == len(ordered) and errors == 0,
        errors=errors, audited_objective_on_reuse=sum(case.learned_cost_enabled for case in ordered),
        fresh_objective_off_expected=sum(not case.learned_cost_enabled for case in ordered),
        smoke=smoke, cases=[case.status() for case in ordered],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Exercise both new conditions on a capped, separate small-route run.')
    args = parser.parse_args()
    output = args.output_dir or (ROOT.with_name(ROOT.name + '-smoke') if args.smoke else ROOT)
    if args.workers < 1:
        parser.error('Use at least one worker')
    if any(output.resolve().is_relative_to(source.resolve()) for source in (trim_all.ROOT, pair.ROOT, final.ROOT)):
        parser.error('Choose an output path outside the sealed studies')
    if args.smoke and output.resolve() == ROOT.resolve():
        parser.error('Choose a separate output directory for the smoke run')
    config, scope, reused, estimates = validate_scope(args.smoke)
    if args.verify_only:
        print(json.dumps(dict(verified=True, route_count=len(config['routes']), reused=len(reused),
                              fresh_case_count=len(reused), longest_first=sorted(estimates, key=estimates.get, reverse=True))))
        return

    output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'The factorial experiment is already running in {output}')
        off_cases, pending = trim_all.stage(output, config, scope, {}, estimates, args.resume)
        new = {key: FactorialCase(case.variant, case.route, case.arm, case.folder, OFF_FRESH, summary=case.summary,
                                  condition=case.condition) for key, case in off_cases.items()}
        cases = dict(reused)
        cases.update({(*key, False): case for key, case in new.items()})
        write_status(output, cases, args.smoke)
        print(json.dumps(dict(queued=len(pending), workers=min(args.workers, len(pending)),
                              first_cases=[new[case.route, case.condition].status()
                                           for _, _, case, _ in pending[:args.workers]])), flush=True)
        if pending:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(pending))) as executor:
                futures = {}
                for _, _, case, job in pending:
                    if args.smoke:
                        job = (*job[:4], min(job[4], scope['maximum_seconds']), *job[5:])
                    future = executor.submit(run_episode, job, pair.CONDITIONS[case.condition])
                    futures[future] = new[case.route, case.condition]
                for future in as_completed(futures):
                    case = futures[future]
                    try:
                        case.summary = future.result()
                    except Exception as error:
                        case.error = repr(error)
                    write_status(output, cases, args.smoke)
                    print(json.dumps(case.status()), flush=True)
        if any(case.error for case in cases.values()):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
