"""Exact-Hessian variant; reuse the same dynamics, objective and acceptance checks."""
from pathlib import Path
from .compiled_shooting import CompiledShootingNMPC, OPTIONS

EXACT_OPTIONS = dict(OPTIONS, **{'ipopt.hessian_approximation': 'exact'})


class ExactShootingNMPC(CompiledShootingNMPC):
    def __init__(self, directory, *, hybrid=False):
        import casadi as ca
        super().__init__(directory, hybrid=hybrid)
        tag = 'kan' if hybrid else 'nominal'
        self.solver = ca.nlpsol('exact_mission_nmpc', 'ipopt',
                               str(Path(directory).resolve()/f'{tag}_solver.so'), EXACT_OPTIONS)
