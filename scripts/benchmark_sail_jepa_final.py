"""Run the selected SAIL-JEPA controller against calibrated Fossen NMPC."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch

from scripts import benchmark_sail_jepa_mismatch as sealed
from scripts.benchmark_greybox_routes import sha, write_json


ROOT = Path('runs/sail-jepa-final-20261210')
PRIORITY_VARIANTS = ('weather_minus', 'hydrodynamics')
SHARED_PROTOCOL_FIELDS = (
    'variant', 'mismatch', 'sensor_seed', 'dt_s', 'radius_m', 'minimum_depth_m', 'start_utc',
    'maximum_seconds', 'plant', 'guidance', 'safety', 'environment_files_sha256', 'compiled',
)


def read_json(path):
    return json.loads(path.read_text())


@dataclass
class Case:
    variant: str
    route: str
    arm: str
    folder: Path
    origin: str
    summary: dict | None = None
    error: str | None = None

    @property
    def stem(self):
        return f'{Path(self.route).stem}_{self.arm}'

    def status(self):
        row = dict(variant=self.variant, route=self.route, arm=self.arm, folder=str(self.folder), origin=self.origin)
        if self.summary is not None:
            row['summary'] = self.summary
        if self.error is not None:
            row['error'] = self.error
        return row


def completed(case, digest):
    trace = case.folder / f'{case.stem}.json.gz'
    if not trace.is_file():
        return None
    progress = case.folder / f'{case.stem}.progress.json'
    info = read_json(progress) if progress.is_file() else {}
    if not info.pop('finished', False):
        with gzip.open(trace, 'rt') as stream:
            info = json.load(stream)['summary']
    if (info['route'], info['arm'], info['variant'], info['protocol_sha256']) != (
        case.route, case.arm, case.variant, digest,
    ):
        raise ValueError(f'Run identity does not match the trace: {trace}')
    return info


def install_reference(source, destination, route, digest):
    destination.mkdir(parents=True, exist_ok=True)
    protocol = destination / 'protocol.json'
    if not protocol.exists():
        shutil.copyfile(source / 'protocol.json', protocol)
    if sha(protocol) != sha(source / 'protocol.json'):
        raise ValueError(f'Sealed reference protocol differs: {protocol}')
    gpx = destination / 'route_snapshot' / route
    if not gpx.exists():
        gpx.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / 'route_snapshot' / route, gpx)
    if sha(gpx) != digest:
        raise ValueError(f'Sealed reference route differs: {gpx}')


def stage_checkpoint(source, case):
    old = source / f'{case.stem}.checkpoint.pt'
    new = case.folder / old.name
    if old.is_file() and not new.exists():
        # Checkpoints are replaced atomically by the episode writer. A linked
        # starting point therefore leaves the archive's original inode intact.
        try:
            os.link(old, new)
        except OSError:
            temporary = new.with_suffix('.copy')
            shutil.copyfile(old, temporary)
            temporary.replace(new)


def make_reference(args, variant, routes, final_protocol, reference, verified):
    baseline_dir = args.output_dir / 'reference' / variant
    if args.max_seconds is not None:
        options = argparse.Namespace(**{**vars(args), 'variant': variant, 'output_dir': baseline_dir,
                                        'arms': ['calibrated_nmpc']})
        run, jobs = sealed.prepare_jobs(options, reference, routes, verified)
        summaries = {row['route']: row for row in run.results}
        cases = [Case(variant, route, 'calibrated_nmpc', baseline_dir, 'baseline', summaries.get(route))
                 for route in routes]
        return cases, jobs

    source = sealed.ROOT / 'missions' / variant
    protocol_path = source / 'protocol.json'
    old = read_json(protocol_path)
    if any(old.get(key) != final_protocol.get(key) for key in SHARED_PROTOCOL_FIELDS):
        raise ValueError(f'The archived calibrated protocol cannot be matched for {variant}')
    if any(final_protocol['sources'].get(path) != value for path, value in old['sources'].items()):
        raise ValueError(f'The calibrated replay source changed for {variant}')
    digest = sha(protocol_path)
    cases, jobs = [], []
    for route in routes:
        route_digest = old['routes'][route]
        cap = old['baseline'][route]['route_time_cap_s']
        if (route_digest != final_protocol['routes'][route]
                or cap != final_protocol['baseline'][route]['route_time_cap_s']):
            raise ValueError(f'The calibrated route or time cap differs for {route}')
        case = Case(variant, route, 'calibrated_nmpc', source, 'archive_reuse')
        case.summary = completed(case, digest)
        if case.summary is None:
            case = Case(variant, route, 'calibrated_nmpc', baseline_dir, 'baseline')
            install_reference(source, baseline_dir, route, route_digest)
            case.summary = completed(case, digest)
            if case.summary is None:
                stage_checkpoint(source, case)
                jobs.append((route, case.arm, str(baseline_dir), str(args.model), cap, args.checkpoint_every,
                             None, variant, args.sensor_seed, str(args.compiled_dir)))
        cases.append(case)
    return cases, jobs


def run_episode(job):
    if job[1] == 'calibrated_nmpc':
        return sealed.episode(job)
    from world.sail_jepa_nmpc_final import FinalForecastIntegratedNMPC, make_final_kernel

    clearance_recovery = False

    class ObservedCoastalGuide(sealed.PersistentCoastalGuidance):
        def reference(self, *args, **kwargs):
            nonlocal clearance_recovery
            result = super().reference(*args, **kwargs)
            clearance_recovery = bool(result[2].get('clearance_recovery'))
            return result

    class GuidedFinalController(FinalForecastIntegratedNMPC):
        def choose(self, *args, **kwargs):
            return super().choose(*args, clearance_recovery=clearance_recovery, **kwargs)

    # Keep one sealed navigation loop for both controller versions. The final
    # arm supplies its factories and observes the guide's clearance flag.
    with patch.multiple(sealed, ForecastIntegratedNMPC=GuidedFinalController,
                        SailJEPANMPCKernel=make_final_kernel, PersistentCoastalGuidance=ObservedCoastalGuide):
        return sealed.episode(job)


def write_status(directory, cases):
    variants = {}
    for case in cases:
        counts = variants.setdefault(case.variant, dict(expected=0, finished=0, completed=0, errors=0,
                                                        archive_reuse=0, final=0))
        counts['expected'] += 1
        counts['finished'] += case.summary is not None
        counts['completed'] += case.summary is not None and case.summary['terminal'] == 'completed'
        counts['errors'] += case.error is not None
        counts['archive_reuse'] += case.origin == 'archive_reuse'
        counts['final'] += case.origin == 'final' and case.summary is not None
    expected = len(cases)
    finished = sum(row['finished'] for row in variants.values())
    write_json(directory / 'matrix_status.json', dict(
        complete=finished == expected, expected=expected, finished=finished,
        archive_reuse=sum(row['archive_reuse'] for row in variants.values()),
        errors=sum(row['errors'] for row in variants.values()), variants=variants,
        cases=[case.status() for case in cases],
    ))


def prepare_run(args, variants, routes, reference):
    from world.sail_jepa_nmpc_final import final_configuration

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'configuration.json'
    configuration = dict(controller=final_configuration(), variants=list(variants), routes=routes,
                         source_matrix=str(sealed.ROOT / 'missions'), maximum_seconds=args.max_seconds)
    if path.exists():
        if not args.resume or read_json(path) != configuration:
            raise ValueError('Resume with the same controller, route set and scenarios, or choose another output directory')
    else:
        write_json(path, configuration)

    sources = (str(Path(__file__)), str(path), 'world/sail_jepa_nmpc_final.py',
               'world/sail_jepa_nmpc_kernel_grid_first.py', 'world/sail_jepa_heel_trim.py')
    cases, jobs, verified = [], [], {}
    for variant in variants:
        folder = args.output_dir / 'missions' / variant
        options = argparse.Namespace(**{**vars(args), 'variant': variant, 'output_dir': folder,
                                        'arms': ['sail_jepa']})
        with patch.object(sealed, 'LOCAL_SOURCES', (*sealed.LOCAL_SOURCES, *sources)):
            run, pending = sealed.prepare_jobs(options, reference, routes, verified)
        summaries = {row['route']: row for row in run.results}
        cases.extend(Case(variant, route, 'sail_jepa', folder, 'final', summaries.get(route)) for route in routes)
        jobs.extend(pending)
        baselines, pending = make_reference(args, variant, routes, read_json(folder / 'protocol.json'), reference, verified)
        cases.extend(baselines)
        jobs.extend(pending)
    return cases, jobs


def run_matrix(args, variants, routes, reference, elapsed):
    cases, jobs = prepare_run(args, variants, routes, reference)
    lookup = {(case.variant, case.route, case.arm): case for case in cases}

    def priority(job):
        route, variant = job[0], job[7]
        if variant in PRIORITY_VARIANTS:
            immediate = {'small route': 0, 'Taranto': 1, 'rotta_corfu_nord': 2}
            return (immediate.get(Path(route).stem, 3), elapsed[route])
        return (4, -elapsed[route])

    jobs.sort(key=priority)
    write_status(args.output_dir, cases)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_episode, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            case = lookup[job[7], job[0], job[1]]
            try:
                case.summary = future.result()
            except Exception as exc:
                case.error = repr(exc)
            write_status(args.output_dir, cases)
            print(json.dumps(case.status()), flush=True)
    if any(case.error for case in cases):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--variants', nargs='+', choices=sealed.SCENARIOS, help='Restrict to selected conditions')
    parser.add_argument('--routes', nargs='+', help='Restrict to selected route stems')
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--max-seconds', type=int, help='Use a shorter cap for a development run')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Use at least one worker')
    if args.max_seconds is not None and (args.max_seconds < 5 or args.max_seconds % 5):
        parser.error('Choose a positive multiple of 5 seconds for the time cap')
    args.model = sealed.MODEL
    args.compiled_dir = sealed.PRIOR_COMPILED
    args.sensor_seed = 42009
    args.checkpoint_every = 2000
    args.stop_after_steps = None
    variants = tuple(dict.fromkeys(args.variants or sealed.SCENARIOS))
    reference = read_json(sealed.REFERENCE / 'comparison.json')['episodes']
    elapsed = {row['route']: row['elapsed_s'] for row in reference}
    routes = [route for route in elapsed if args.routes is None or Path(route).stem in args.routes]
    if not routes or args.routes is not None and {Path(route).stem for route in routes} != set(args.routes):
        parser.error('Choose route stems from the sealed benchmark')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'A benchmark is already running in {args.output_dir}')
        run_matrix(args, variants, routes, reference, elapsed)


if __name__ == '__main__':
    main()
