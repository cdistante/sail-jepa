"""Use the attached route directory with explicit route-disjoint data splits."""
import gzip
import json
from pathlib import Path
import numpy as np
from scripts.benchmark_greybox_routes import sha, write_json

ROOT = Path('runs/jepa-routes-20261208')
ARMS = ('mpc_grid', 'nmpc_nominal', 'jepa_frozen')


def main():
    directory = ROOT/'data'
    directory.mkdir(parents=True, exist_ok=True)
    registry_path = Path('runs/guidance-recovery-20261206/comparison_final.json')
    registry = json.loads(registry_path.read_text())['registry']
    manifest = dict(kind='route_disjoint_multiroute_simulator_data', dt_s=5,
        registry=dict(path=str(registry_path), sha256=sha(registry_path)), sources=[], routes={},
        split_policy='Four AIS routes and offshore_train_spokes for training; offshore_validation_spokes for validation; offshore_final_spokes for test. All current_route GPX files are excluded from fitting.',
        limitations='GPX files specify geometry, not measured dynamics. Data are previously verified Fossen 6-DOF trajectories. Same weather archive across route splits; previous experiments already inspected these routes, so this is not a blind benchmark.')
    for route in sorted(Path('experiments/routes').rglob('*.gpx')):
        split = 'validation' if route.stem == 'offshore_validation_spokes' else 'test' if route.stem == 'offshore_final_spokes' else 'train'
        manifest['routes'][str(route)] = dict(split=split, sha256=sha(route))
        for arm in ARMS:
            record = next(r for r in registry if r['route'] == str(route) and r['arm'] == arm)
            assert record['summary']['terminal'] == 'completed'
            assert record['summary']['route_sha256'] == sha(route)
            source = Path(record['trace_path'])
            assert sha(source) == record['trace_sha256']
            with gzip.open(source, 'rt') as stream:
                trace = json.load(stream)['trace']
            states = np.array([r['state'] for r in trace], dtype=np.float32)
            times = np.array([r['time_s'] for r in trace])
            assert np.allclose(np.diff(times), 5, rtol=0, atol=1e-8)
            actions = np.array([r['command_deg'] for r in trace], dtype=np.float32)/15
            env = np.array([[r['wind']['u']/10, r['wind']['v']/10, r['current']['u'], r['current']['v'],
                             r['wave']['height']/2, r['wave']['peak_period']/10,
                             np.sin(np.radians(r['wave']['direction'])), np.cos(np.radians(r['wave']['direction']))]
                            for r in trace], dtype=np.float32)
            output = directory/f'{split}_{route.stem}_{arm}.npz'
            np.savez_compressed(output, states=states, actions=actions, env=env, times=times)
            manifest['sources'].append(dict(route=str(route), split=split, arm=arm, source=str(source),
                source_sha256=sha(source), output=str(output), output_sha256=sha(output), frames=len(states),
                reverse_or_slow_fraction=float(np.mean(states[:, 6] < .05))))
            print(split, route.stem, arm, len(states), flush=True)
    write_json(directory/'manifest.json', manifest)


if __name__ == '__main__':
    main()
