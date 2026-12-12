"""Extract chronological 6-DOF sequences; split by complete behaviour trajectory."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path('runs/jepa-methods-20261207')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = ROOT/'data'
    root.mkdir(parents=True, exist_ok=True)
    registry = json.loads(Path('runs/guidance-recovery-20261206/comparison_final.json').read_text())['registry']
    groups = {'train': ('mpc_grid', 'nmpc_nominal', 'jepa_frozen'),
              'validation': ('adajepa_online',), 'test': ('kan_jepa_frozen',)}
    manifest = dict(route='offshore_train_spokes', dt_s=5, window_frames=33,
                    split='Disjoint complete controller trajectories; same training route/weather. Windows never cross trajectories.',
                    limitations='Simulator data only. Training-route results are in-sample; other routes are development benchmarks, not untouched sea trials.', sources=[])
    for split, arms in groups.items():
        for arm in arms:
            record = next(r for r in registry if 'offshore_train_spokes' in r['route'] and r['arm'] == arm)
            path = Path(record['trace_path'])
            assert sha(path) == record['trace_sha256']
            with gzip.open(path, 'rt') as stream:
                trace = json.load(stream)['trace']
            times = np.array([r['time_s'] for r in trace])
            assert np.allclose(np.diff(times), 5, rtol=0, atol=1e-8)
            states = np.array([r['state'] for r in trace], dtype=np.float32)
            actions = np.array([r['command_deg'] for r in trace], dtype=np.float32)/15
            env = np.array([[r['wind']['u']/10, r['wind']['v']/10,
                             r['current']['u'], r['current']['v'],
                             r['wave']['height']/2, r['wave']['peak_period']/10,
                             np.sin(np.radians(r['wave']['direction'])),
                             np.cos(np.radians(r['wave']['direction']))] for r in trace], dtype=np.float32)
            dest = root/f'{split}_{arm}.npz'
            np.savez_compressed(dest, states=states, actions=actions, env=env, times=times)
            manifest['sources'].append(dict(split=split, arm=arm, source=str(path), source_sha256=sha(path),
                                            output=str(dest), output_sha256=sha(dest), frames=len(states)))
            print(split, arm, len(states), flush=True)
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
