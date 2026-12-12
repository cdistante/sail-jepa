"""CLI for evidence analysis, replay preflight, and a synthetic smoke test."""

import argparse
import json
from pathlib import Path

from . import assets, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(prog='sail-jepa', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    analysis = commands.add_parser('evidence', help='Verify and summarize the normalized paper supplement.')
    analysis.add_argument('directory', type=Path, help='Directory containing evidence.json and its CSV tables')
    inputs = commands.add_parser('check-assets', help='Verify external replay files by SHA-256.')
    inputs.add_argument('--manifest', type=Path, required=True, help='Local JSON manifest supplied with the replay archive.')
    inputs.add_argument('--root', type=Path, default=Path.cwd())
    inputs.add_argument('--profile', action='append', metavar='PROFILE', help='A profile from the supplied manifest. Repeat to combine profiles.')
    inputs.add_argument('--list', action='store_true', help='Describe the profiles in the supplied manifest.')
    commands.add_parser('smoke', help='Run a synthetic Fossen step and a SAIL-JEPA model forward pass.')
    options = parser.parse_args(argv)
    try:
        if options.command == 'evidence':
            report = evidence.analyze(options.directory)
        elif options.command == 'smoke':
            from .smoke import run

            report = run()
        else:
            manifest = assets.load_manifest(options.manifest)
            profiles = manifest['profiles']
            if options.list:
                report = profiles
            else:
                selected = options.profile or ['matrix-rerun']
                unknown = sorted(set(selected) - profiles.keys())
                if unknown:
                    inputs.error(f'Unknown profile(s) {", ".join(unknown)}. Choose from {", ".join(sorted(profiles))}.')
                report = assets.check(options.root, manifest, selected)
    except (OSError, KeyError, ValueError, ImportError) as error:
        parser.exit(1, f'sail-jepa: {error}\n')
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get('ok', True) else 1
