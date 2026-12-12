"""Run a fresh weather-minus Final SAIL-JEPA pair with physical heel trim on/off."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

from scripts import benchmark_sail_jepa_final as final
from scripts import benchmark_sail_jepa_mismatch as sealed
from scripts.benchmark_greybox_routes import sha, write_json
from world import sail_jepa_nmpc_final as controls
from world.sail_jepa_heel_trim import HeelTrimDecision


ROOT = Path('runs/sail-jepa-trim-ablation-20261210')
MATRIX = final.ROOT
VARIANT = 'weather_minus'
MISSION_ROUTE = 'offshore_final_spokes'
ARM = 'sail_jepa'
CONDITIONS = {'trim_on': True, 'trim_off': False}
EXPECTED_MATRIX_CASES = 340


def matrix_gate(matrix):
    """Require the entire finalized matrix and its matching independent audit."""
    status_path = matrix / 'matrix_status.json'
    audit_path = matrix / 'verification.json'
    status_snapshot = status_path.read_bytes()
    matrix_digest = hashlib.sha256(status_snapshot).hexdigest()
    status = json.loads(status_snapshot)
    audit_snapshot = audit_path.read_bytes()
    audit = json.loads(audit_snapshot)
    cases = status.get('cases', [])
    identities = {(c.get('variant'), c.get('route'), c.get('arm')) for c in cases}
    if not (status.get('complete') is True
            and status.get('expected') == status.get('finished') == len(cases) == len(identities) == EXPECTED_MATRIX_CASES
            and status.get('errors') == 0
            and all(c.get('summary', {}).get('terminal') and not c.get('error') for c in cases)):
        raise ValueError('The full Final matrix has not closed with 340 terminal summaries and no runner errors')
    if not (audit.get('complete') is True and audit.get('audited_terminal_cases') == EXPECTED_MATRIX_CASES
            and audit.get('audit_errors') == [] and audit.get('runner_matrix_status') == status
            and audit.get('runner_matrix_sha256', matrix_digest) == matrix_digest):
        raise ValueError('The strict audit must verify all 340 cases from the current Final matrix snapshot')
    if status_path.read_bytes() != status_snapshot or audit_path.read_bytes() != audit_snapshot:
        raise ValueError('The Final matrix status or audit changed during the launch check')
    return dict(matrix_status=dict(path=str(status_path), sha256=matrix_digest),
                strict_audit=dict(path=str(audit_path), sha256=hashlib.sha256(audit_snapshot).hexdigest()),
                audited_terminal_cases=EXPECTED_MATRIX_CASES)


class DisabledHeelTrim:
    """Measure the trigger on the selected path without trying another flap."""

    def __init__(self, real_trim):
        self.real_trim = real_trim

    def apply(self, command, path, state, forcing, anchor, direction, previous, *, path_safe, command_bounds=None):
        direction = np.asarray(direction, dtype=float)
        peak, excess, progress = self.real_trim._metrics(path, state, direction / np.linalg.norm(direction))
        config = self.real_trim.config
        return HeelTrimDecision(command, path, dict(
            heel_trim_triggered=peak > config.heel_soft_limit_deg, heel_trim_applied=False,
            reason='ablation_disabled', original_command_deg=np.degrees(command).tolist(),
            base_peak_heel_deg=peak, final_peak_heel_deg=peak,
            base_heel_excess_deg_sq=excess, final_heel_excess_deg_sq=excess,
            base_progress_m=progress, final_progress_m=progress,
            progress_loss_budget_m=config.max_positive_progress_loss_fraction * max(progress, 0.),
            evaluated_alternatives=0, feasible_reducing_alternatives=0, rejected_alternatives={},
            base_physical_cost=None, final_physical_cost=None,
            command_bounds_deg=np.degrees(command_bounds).tolist(), trust_bounds_applied=command_bounds is not None,
        ))


def run_episode(job, enabled):
    original = controls.FinalForecastIntegratedNMPC

    class TrimConditionController(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if not enabled:
                self.heel_trim = DisabledHeelTrim(self.heel_trim)

        def choose(self, *args, **kwargs):
            decision = super().choose(*args, **kwargs)
            self.last_diagnostics['heel_trim_enabled'] = enabled
            return decision

    # This still runs the exact Final navigation wrapper, including the
    # preserved guide and the trim-only clearance recovery flag.
    with patch.object(controls, 'FinalForecastIntegratedNMPC', TrimConditionController):
        return final.run_episode(job)


def verify_inputs(protocol):
    sources = dict(protocol['sources'])
    for group in ('compiled', 'environment_files_sha256'):
        sources.update(protocol[group])
    for key in ('model', 'reference_protocol', 'standalone_protocol'):
        record = protocol[key]
        sources[record['path']] = record['sha256']
    for path, digest in sources.items():
        if sha(Path(path)) != digest:
            raise ValueError(f'Frozen Final input changed: {path}')


def stage_arm(folder, protocol, original_protocol, route, resume):
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / 'protocol.json'
    if destination.exists():
        if not resume or final.read_json(destination) != protocol:
            raise ValueError(f'Resume only the same frozen ablation protocol: {destination}')
    elif any(folder.iterdir()):
        raise ValueError(f'Refusing to start an experiment in a nonempty directory without a protocol: {folder}')
    expected_route_sha = protocol['routes'][route]
    source_gpx = original_protocol.parent / 'route_snapshot' / route
    if sha(source_gpx) != expected_route_sha:
        raise ValueError(f'Frozen Final route changed: {source_gpx}')
    # Pin identity before staging the snapshot so an interrupted copy can be resumed.
    if not destination.exists():
        write_json(destination, protocol)
    snapshot = folder / 'route_snapshot' / route
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        temporary = snapshot.with_suffix('.copy')
        shutil.copyfile(source_gpx, temporary)
        temporary.replace(snapshot)
    if sha(snapshot) != expected_route_sha:
        raise ValueError(f'Ablation route snapshot changed: {snapshot}')
    return sha(destination)


def prepare_pair(output, matrix, gate, smoke, resume):
    source = matrix / 'missions' / VARIANT / 'protocol.json'
    archived = final.read_json(source)
    configuration = final.read_json(matrix / 'configuration.json')
    if configuration['controller'] != controls.final_configuration() or archived.get('maximum_seconds') is not None:
        raise ValueError('Ablation requires the uncapped, promoted Final controller protocol')
    stem = 'small route' if smoke else MISSION_ROUTE
    candidates = [path for path in archived['routes'] if Path(path).stem == stem]
    if len(candidates) != 1 or archived['variant'] != VARIANT or archived['arms'] != [ARM]:
        raise ValueError('The exact Final weather-minus route and arm must be present in the matrix protocol')
    route = candidates[0]
    verify_inputs(archived)
    protocol = deepcopy(archived)
    for key in ('routes', 'baseline'):
        protocol[key] = {route: protocol[key][route]}
    protocol['maximum_seconds'] = 200 if smoke else None
    runner_source = str(Path(__file__).relative_to(Path.cwd()))
    protocol['sources'][runner_source] = sha(Path(runner_source))
    protocol['trim_ablation'] = dict(
        fresh_t0=True, execution_policy='Only physical heel trim is enabled or disabled',
        matrix_protocol=dict(path=str(source), sha256=sha(source)), smoke=smoke,
        matrix_completion_gate=gate,
    )
    cap = int(protocol['baseline'][route]['route_time_cap_s'])
    if smoke:
        cap = min(cap, 200)
    entries, pending = {}, {}
    for name, enabled in CONDITIONS.items():
        folder = output / 'missions' / name
        own_protocol = dict(protocol, trim_ablation=dict(protocol['trim_ablation'], enabled=enabled))
        digest = stage_arm(folder, own_protocol, source, route, resume)
        entry = final.Case(VARIANT, route, ARM, folder, name)
        entry.summary = final.completed(entry, digest)
        entries[name] = entry
        if entry.summary is None:
            pending[name] = (route, ARM, str(folder), archived['model']['path'], cap, 2000, None,
                             VARIANT, archived['sensor_seed'], str(sealed.PRIOR_COMPILED))
    return entries, pending


def write_status(output, entries, smoke):
    finished = sum(entry.summary is not None for entry in entries.values())
    errors = sum(entry.error is not None for entry in entries.values())
    write_json(output / 'pair_status.json', dict(
        expected=len(CONDITIONS), finished=finished, complete=finished == len(CONDITIONS) and errors == 0,
        errors=errors, smoke=smoke, cases={name: entry.status() for name, entry in entries.items()},
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, help='Use a separate folder for the matched pair')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--resume', action='store_true', help='Resume this pair from its own checkpoints')
    parser.add_argument('--smoke', action='store_true', help='Use a different short route with a 200 s cap')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Use at least one worker')
    output = args.output_dir or (ROOT.with_name(ROOT.name + '-smoke') if args.smoke else ROOT)
    if output.resolve().is_relative_to(MATRIX.resolve()):
        parser.error('Choose an output folder outside the archived Final matrix')
    if args.smoke and output.resolve() == ROOT.resolve():
        parser.error('Choose a separate output folder for a smoke run')
    try:
        gate = None if args.smoke else matrix_gate(MATRIX)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'The pair is already running in {output}')
        entries, pending = prepare_pair(output, MATRIX, gate, args.smoke, args.resume)
        write_status(output, entries, args.smoke)
        if pending:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(pending))) as executor:
                futures = {executor.submit(run_episode, job, CONDITIONS[name]): name for name, job in pending.items()}
                for future in as_completed(futures):
                    name = futures[future]
                    entry = entries[name]
                    try:
                        entry.summary = future.result()
                    except Exception as error:
                        entry.error = repr(error)
                    write_status(output, entries, args.smoke)
                    print(json.dumps(entry.status()), flush=True)
        if any(entry.error for entry in entries.values()):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
