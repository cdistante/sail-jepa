"""Package the independently probed exact-Hessian solvers for a fresh batch."""
import argparse
import json
from pathlib import Path
import shutil
from scripts.benchmark_greybox_routes import sha, write_json
from world.exact_shooting import EXACT_OPTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out, previous = args.output_dir, args.previous_root
    out.mkdir(parents=True, exist_ok=True)
    probes = {}
    for tag in ('nominal', 'kan'):
        for extension in ('c', 'so'):
            shutil.copy2(previous/'hessian_probe'/f'{tag}_exact.{extension}', out/f'{tag}_solver.{extension}')
            shutil.copy2(previous/'compiled'/f'{tag}_rollout.{extension}', out/f'{tag}_rollout.{extension}')
        shutil.copy2(previous/'compiled'/f'{tag}_reference.casadi', out/f'{tag}_reference.casadi')
        probes[tag] = json.loads((previous/'hessian_probe'/f'{tag}_results.json').read_text())
    write_json(out/'build.json', dict(kind='compiled_single_shooting_exact_hessian', options=EXACT_OPTIONS,
        origin=str(previous), compiler='gcc -O3 -fPIC -shared, no fast-math',
        inputs={str(p): sha(p) for p in (previous/'compiled').glob('*.json')},
        probes={str(p): sha(p) for p in (previous/'hessian_probe').glob('*')},
        generated={str(p): sha(p) for p in out.glob('*') if p.suffix in ('.so', '.c', '.casadi')}))
    write_json(out/'verification.json', dict(rollout_equivalence=json.loads((previous/'compiled/verification.json').read_text()),
        exact_hessian_probes=probes, note='The rollout libraries are byte-identical to the verified original; the solver now uses exact second derivatives.'))
    print('Packaged exact-Hessian solvers:', out)


if __name__ == '__main__':
    main()
