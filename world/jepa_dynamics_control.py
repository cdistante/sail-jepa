"""Frozen, validated dissipative dynamics inside NMPC, without a proposal gate."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from world.exact_shooting import ExactShootingNMPC


class DissipativeNMPC(ExactShootingNMPC):
    def __init__(self, directory):
        super().__init__(directory, hybrid=True)
        self.coefficients = json.loads((Path(directory)/'calibration.json').read_text())['coefficients']

    def choose(self, *args, **kwargs):
        result = super().choose(*args, **kwargs)
        self.last_diagnostics.update(residual_model_active=True,
            residual_coefficients=self.coefficients, context_pruned=True)
        return result


def build_calibrated(directory, data_directory):
    """Fit only training labels; compile exactly the old objective/horizon/solver."""
    import shutil
    from world.jepa_dynamics import symbolic_residual
    from world.compiled_shooting import build_libraries
    from scripts.benchmark_greybox_routes import sha, write_json
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    paths=sorted(Path(data_directory).glob('train_diverse_*.npz'))
    b,y=[],[]
    for path in paths:
        d=np.load(path);b.append(d['basis'][:,15]);y.append(d['residual_loads'][:,15])
    b,y=np.concatenate(b),np.concatenate(y)
    coefficients=np.round((b*y).sum(0)/(b*b).sum(0),6)
    error=float(np.max(abs(b*coefficients-y)))
    if not 0 <= coefficients.min() <= coefficients.max() <= 1 or error>1e-5:
        raise ValueError('Training labels do not support this constant calibration')
    write_json(directory/'calibration.json',dict(coefficients=coefficients.tolist(),training_max_load_error=error,
        sources={str(p):sha(p) for p in paths},truth_parameters_used_for_fit=False))
    residual=directory/'residual.casadi'
    symbolic_residual(coefficients).save(str(residual))
    build_libraries(directory,residual,hessian='exact')
    # Nominal graph is reused byte-for-byte; the physical guide is unchanged.
    source=Path('runs/guidance-recovery-20261206/compiled')
    for path in source.glob('nominal_*'):
        if path.suffix in ('.so','.json','.casadi'):shutil.copy2(path,directory/path.name)
