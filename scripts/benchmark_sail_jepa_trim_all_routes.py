"""Run trim-on/off over the complete Final weather-minus route inventory."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import shutil

from scripts import benchmark_sail_jepa_final as final
from scripts import benchmark_sail_jepa_mismatch as sealed
from scripts import benchmark_sail_jepa_trim_ablation as pair
from scripts.benchmark_greybox_routes import sha, write_json
from world.sail_jepa_nmpc_final import final_configuration


ROOT = Path('runs/sail-jepa-trim-all-routes-20261211')
MATRIX = final.ROOT
ARCHIVED_PAIR = pair.ROOT
EXPECTED_ROUTES = 17


def file_record(path):
    return dict(path=str(path), sha256=sha(path))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


@dataclass
class RoutePairCase(final.Case):
    condition: str = ''

    def status(self):
        return dict(super().status(), condition=self.condition)


def certified_offshore(route, archived, matrix_protocol, gate):
    """Re-register only the two independently audited fresh raw launches."""
    verification_file = ARCHIVED_PAIR / 'verification.json'
    registry_file = ARCHIVED_PAIR / 'pair_status.json'
    verification_seal = file_record(verification_file)
    registry_seal = file_record(registry_file)
    verification, registry = final.read_json(verification_file), final.read_json(registry_file)
    require(verification['complete'] and verification['route'] == route
            and verification['variant'] == pair.VARIANT and not verification['time_limited_pilot']
            and verification['paired']['pretrim_prefix']['attribution_valid'],
            'Existing offshore pair lacks a complete and valid fresh-pair audit')
    require(registry['complete'] and registry['finished'] == registry['expected'] == 2
            and registry['errors'] == 0 and not registry['smoke']
            and set(registry['cases']) == set(verification['cases']) == set(pair.CONDITIONS),
            'Existing offshore pair registry does not contain two finalized matching conditions')
    audit_protocol = verification['final_matrix_protocol']
    require(audit_protocol['path'] == matrix_protocol['path']
            and audit_protocol['sha256'] == matrix_protocol['sha256']
            and audit_protocol['matrix_status_sha256'] == gate['matrix_status']['sha256']
            and audit_protocol['matrix_audit'] == gate['strict_audit'],
            'Existing offshore audit does not match the finalized Final matrix')
    for path, digest in verification['audit_sources_sha256'].items():
        require(sha(Path(path)) == digest, f'Existing offshore audit source changed: {path}')

    protocols, source_arms, cases = {}, {}, {}
    for condition, enabled in pair.CONDITIONS.items():
        folder = ARCHIVED_PAIR / 'missions' / condition
        protocol_path = folder / 'protocol.json'
        protocol_seal = file_record(protocol_path)
        protocol = final.read_json(protocol_path)
        expected = deepcopy(archived)
        for field in ('routes', 'baseline'):
            expected[field] = {route: expected[field][route]}
        for field in expected.keys() - {'sources'}:
            require(protocol[field] == expected[field], f'Existing offshore protocol changed in {field}: {condition}')
        for source, digest in expected['sources'].items():
            require(protocol['sources'].get(source) == digest, f'Existing offshore Final source mismatch: {source}')
        for source, digest in protocol['sources'].items():
            if source not in expected['sources']:
                require(sha(Path(source)) == digest, f'Existing fresh pair source changed: {source}')
        scope = protocol['trim_ablation']
        require(scope['enabled'] is enabled and scope['fresh_t0'] is True and scope['smoke'] is False
                and scope['matrix_protocol'] == matrix_protocol and scope['matrix_completion_gate'] == gate,
                f'Existing offshore trim policy differs: {condition}')
        require(sha(folder / 'route_snapshot' / route) == archived['routes'][route],
                f'Existing offshore route snapshot changed: {condition}')
        case = RoutePairCase(pair.VARIANT, route, pair.ARM, folder, 'audited_pair_reuse', condition=condition)
        trace = folder / f'{case.stem}.json.gz'
        audit = verification['cases'][condition]
        trace_seal = file_record(trace)
        summary = final.completed(case, protocol_seal['sha256'])
        ledger = registry['cases'][condition]
        require(audit['trace_path'] == trace_seal['path'] and audit['trace_sha256'] == trace_seal['sha256']
                and audit['protocol_sha256'] == protocol_seal['sha256']
                and summary is not None and summary == audit['summary'] == ledger['summary']
                and ledger['folder'] == str(folder) and ledger['origin'] == condition,
                f'Existing offshore audit, trace, or registry does not match: {condition}')
        case.summary = summary
        cases[condition] = case
        source_arms[condition] = dict(folder=str(folder), protocol=protocol_seal, trace=trace_seal)
        protocols[condition] = protocol
    shared = deepcopy(protocols['trim_on'])
    shared['trim_ablation']['enabled'] = False
    require(shared == protocols['trim_off'], 'Existing offshore pair differs beyond physical heel-trim execution')
    require(file_record(verification_file) == verification_seal and file_record(registry_file) == registry_seal,
            'The existing offshore pair audit changed during verification')
    return cases, protocols['trim_on'], dict(route=route, study=str(ARCHIVED_PAIR), verification=verification_seal,
                                             pair_status=registry_seal, arms=source_arms)


def validate_scope():
    gate = pair.matrix_gate(MATRIX)
    matrix_path = MATRIX / 'missions' / pair.VARIANT / 'protocol.json'
    matrix_protocol = file_record(matrix_path)
    archived = final.read_json(matrix_path)
    matrix_configuration = final.read_json(MATRIX / 'configuration.json')
    routes = archived['routes']
    require(set(routes) == set(matrix_configuration['routes']) and len(routes) == EXPECTED_ROUTES
            and len({Path(route).stem for route in routes}) == EXPECTED_ROUTES
            and set(archived['baseline']) == set(routes),
            'Final weather-minus route inventory differs from the canonical 17 routes')
    require(matrix_configuration['controller'] == final_configuration() and archived['arms'] == [pair.ARM]
            and archived['variant'] == pair.VARIANT and archived['maximum_seconds'] is None,
            'Expected the sealed uncapped Final weather-minus controller protocol')
    pair.verify_inputs(archived)
    for route, expected in routes.items():
        require(sha(matrix_path.parent / 'route_snapshot' / route) == expected, f'Frozen route changed: {route}')
    reused_route, = (route for route in routes if Path(route).stem == pair.MISSION_ROUTE)
    reused, source_pair_protocol, reuse_config = certified_offshore(reused_route, archived, matrix_protocol, gate)
    matrix_status = final.read_json(MATRIX / 'matrix_status.json')
    times = {row['route']: row['summary']['wall_seconds'] for row in matrix_status['cases']
             if row['variant'] == pair.VARIANT and row['arm'] == pair.ARM}
    require(set(times) == set(routes), 'Final weather-minus case roster changed')
    require(file_record(matrix_path) == matrix_protocol and pair.matrix_gate(MATRIX) == gate,
            'The Final matrix sources changed during verification')
    source_path = str(Path(__file__).relative_to(Path.cwd()))
    config = dict(kind='weather_minus_trim_ablation_all_routes', variant=pair.VARIANT, routes=routes,
                  conditions=pair.CONDITIONS, controller=matrix_configuration['controller'],
                  matrix_protocol=matrix_protocol, matrix_completion_gate=gate, offshore_reuse=reuse_config,
                  runner=file_record(Path(source_path)))
    local_protocol = deepcopy(archived)
    for field in ('routes', 'baseline'):
        local_protocol[field].pop(reused_route)
    local_protocol['sources'] = dict(source_pair_protocol['sources'], **{source_path: config['runner']['sha256']})
    local_protocol['trim_ablation'] = source_pair_protocol['trim_ablation']
    return config, local_protocol, reused, times


def stage(output, config, shared_protocol, reused, estimate, resume):
    config_path = output / 'configuration.json'
    if config_path.is_file():
        require(resume and final.read_json(config_path) == config, 'Resume only the same frozen all-route comparison')
    else:
        require(not (output / 'missions').exists(), 'Refusing to overwrite an existing mission directory')
        write_json(config_path, config)
    canonical = Path(config['matrix_protocol']['path']).parent / 'route_snapshot'
    cases = {(case.route, condition): case for condition, case in reused.items()}
    pending = []
    for condition, enabled in pair.CONDITIONS.items():
        folder = output / 'missions' / condition
        folder.mkdir(parents=True, exist_ok=True)
        scope = dict(shared_protocol, trim_ablation=dict(shared_protocol['trim_ablation'], enabled=enabled))
        protocol_path = folder / 'protocol.json'
        if protocol_path.is_file():
            require(resume and final.read_json(protocol_path) == scope, f'Ablation protocol changed: {protocol_path}')
        else:
            require(not any(folder.iterdir()), f'Refusing to reuse a nonempty directory without a protocol: {folder}')
            write_json(protocol_path, scope)
        digest = sha(protocol_path)
        for route, route_sha in scope['routes'].items():
            snapshot = folder / 'route_snapshot' / route
            if not snapshot.is_file():
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                temporary = snapshot.with_suffix('.copy')
                shutil.copyfile(canonical / route, temporary)
                temporary.replace(snapshot)
            require(sha(snapshot) == route_sha, f'Ablation snapshot changed: {snapshot}')
            case = RoutePairCase(pair.VARIANT, route, pair.ARM, folder, 'fresh', condition=condition)
            case.summary = final.completed(case, digest)
            cases[route, condition] = case
            if case.summary is None:
                cap = int(scope['baseline'][route]['route_time_cap_s'])
                job = (route, pair.ARM, str(folder), scope['model']['path'], cap, 2000, None,
                       pair.VARIANT, scope['sensor_seed'], str(sealed.PRIOR_COMPILED))
                pending.append((estimate[route], cap, case, job))
    pending.sort(key=lambda item: (-item[0], -item[1], item[2].route, not pair.CONDITIONS[item[2].condition]))
    return cases, pending


def write_status(output, cases):
    ordered = [case for _, case in sorted(cases.items())]
    finished = sum(case.summary is not None for case in ordered)
    errors = sum(case.error is not None for case in ordered)
    write_json(output / 'pair_status.json', dict(expected=2 * EXPECTED_ROUTES, finished=finished,
        complete=finished == 2 * EXPECTED_ROUTES and errors == 0, errors=errors,
        audited_pair_reuse=sum(case.origin == 'audited_pair_reuse' for case in ordered),
        cases=[case.status() for case in ordered]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--verify-only', action='store_true', help='Verify every shared input and both archived executions without staging a run.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Use at least one worker')
    if args.output_dir.resolve().is_relative_to(MATRIX.resolve()) or args.output_dir.resolve().is_relative_to(ARCHIVED_PAIR.resolve()):
        parser.error('Choose an output directory outside both archived studies')
    config, scope, reused, estimate = validate_scope()
    if args.verify_only:
        print(json.dumps(dict(verified=True, total_route_count=len(config['routes']),
                              fresh_case_count=2 * len(scope['routes']), audited_reused_case_count=len(reused),
                              longest_first=[Path(route).stem for route in sorted(scope['routes'], key=estimate.get, reverse=True)])))
        return
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'The all-route pair is already running in {output}')
        cases, pending = stage(output, config, scope, reused, estimate, args.resume)
        write_status(output, cases)
        print(json.dumps(dict(queued=len(pending), workers=min(args.workers, len(pending)),
                              first_cases=[case.status() for _, _, case, _ in pending[:args.workers]])), flush=True)
        if pending:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(pending))) as executor:
                futures = {executor.submit(pair.run_episode, job, pair.CONDITIONS[case.condition]): case
                           for _, _, case, job in pending}
                for future in as_completed(futures):
                    case = futures[future]
                    try:
                        case.summary = future.result()
                    except Exception as error:
                        case.error = repr(error)
                    write_status(output, cases)
                    print(json.dumps(case.status()), flush=True)
        if any(case.error for case in cases.values()):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
