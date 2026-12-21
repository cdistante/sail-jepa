"""Re-run the v1 (peer-study seed 42) scorer on the three sealed v2 protocols.

The matched observation boundary, chart checks, forcing and optimizer come from
the v2 harness. The original weights, mean-only forecast, score, fit and gates
come from the earlier comparison. No test-time weight updates or v2 latent input.
"""
from pathlib import Path
from unittest.mock import patch
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
from argparse import ArgumentParser
import fcntl
import json
from scripts import pilot_sail_v2 as base, pilot_tack_pairs as offshore
from scripts.sail_peer_closedloop import load_refit
from scripts.benchmark_greybox_routes import sha, write_json
from scripts.train_sail_v2 import verify
from scripts.prepare_sail_v2_future import archive_checks
from world.sail_jepa_nmpc_revised import ForecastIntegratedNMPC
from world.sail_jepa_nmpc_final import FinalForecastCostConfig,make_final_kernel
from world.sail_v2_nmpc import _packet
import torch
import numpy as np

PARENT=Path('runs/sail-v2-20261219')
STUDY=PARENT/'study'
PAIRS=PARENT/'tack-pairs'
OUT=PARENT/'version-comparison'
V1=Path('runs/sail-peer-all17-20261215')
SUITES={'small':STUDY/'scaled','hour':STUDY/'scaled-offshore','leg':PAIRS/'navigation'}
def read(path):
    return json.loads(path.read_text())
WEIGHT=read(V1/'plan.json')['models']['jepa_seed42']


class MatchedV1:
    """Adapter for the peer-study forecast on the common phase-blind grid."""
    def __init__(self):
        self.kernel=make_final_kernel()
        self.cfg=FinalForecastCostConfig()
        self.guide=ForecastIntegratedNMPC(load_refit(Path(WEIGHT['path'])),self.kernel,self.kernel,self.cfg)
        self.time=-1
        self.last_diagnostics={}
        self._inputs=None

    def prepare(self,packet,imu,route_context,t):
        verify(t>self.time,'Step order')
        self.time=t
        inputs=_packet(packet,imu,route_context) if t>=self.cfg.history_seconds else None
        self.obs=None if inputs is None else inputs.obs
        # The v1 encoder never receives the IMU or route-context tensors.
        return None

    def choose(self,state,forcing,anchor,direction,previous,*,path_safe,depth_m,coastal_clearance_m,recovery):
        verify(not state[[2,8,12]].any() and not forcing[4:10].any(),'Hidden state entered v1')
        case=state,forcing,anchor,direction,previous
        if self.obs is None or recovery:
            cmd,path=self.kernel.choose(*case,path_safe=path_safe)
            d=dict(self.kernel.last_diagnostics)
            reason='recovery' if recovery else 'history_or_inputs'
            beta=np.zeros(6)
        else:
            cmd,path=self.guide.choose(self.obs,*case,elapsed=self.time,path_safe=path_safe,
                          depth_m=depth_m,coastal_clearance_m=coastal_clearance_m)
            d=dict(self.guide.last_diagnostics)
            beta=np.asarray(d.get('forecast_coefficients') or [0.]*6)
            reason='active' if np.any(beta) else d.get('forecast_reason') or 'zero_correction'
        if not path_safe(path[:2].T):
            raise RuntimeError('No chart-safe command')
        self.last_diagnostics=dict(d,beta_l1=float(abs(beta).sum()),coefficients=beta.tolist(),
                                 forecast_reason=reason,forecast_active=bool(np.any(beta)))
        return cmd,path

    def commit(self, command):
        return {}


def protocol():
    source=[Path('scripts/compare_sail_generations.py'), Path('scripts/sail_peer_closedloop.py'),
            Path('scripts/retrain_sail_jepa_star_variation.py'),Path('world/sail_jepa_nmpc.py'),
            Path('world/sail_jepa_nmpc_final.py'),Path('world/sail_jepa.py')]
    verify(sha(WEIGHT['path'])==WEIGHT['sha256'],'Changed v1 weights')
    verify(read(V1/'final_audit.json')['checksums']['plan.json']==sha(V1/'plan.json'),'Peer plan changed')
    suites={}
    for name,p in SUITES.items():
        spec=read(p/'protocol.json')
        receipt=read(p/'audit.json')
        verify(receipt['status']=='passed' and receipt['episodes']==45 and not receipt['smoke'],'Missing parent audit')
        verify(all(sha(f)==h for f,h in spec['source_sha256'].items()),'Changed parent simulator')
        verify(sha(p/'protocol.json')==(receipt['files'] if name=='leg' else receipt['file_sha256'])['protocol.json'],
               'Parent protocol seal')
        suites[name]=dict(days=spec['days'],scenarios=list(spec['scenarios']),cap=spec['cap_s'],route=spec['route'],
            parent=str(p),protocol_sha256=sha(p/'protocol.json'),audit_sha256=sha(p/'audit.json'))
    return dict(model=WEIGHT,peer_plan_sha256=sha(V1/'plan.json'),suites=suites,seed=42,
          sources={str(s):sha(s) for s in source},
          matching='Common phase-blind Fossen information, clock, maps, low-rate observations, navigation safeguards, physical fallback, IPOPT budget 20 and warm start. No trim or AIS. V1 uses the peer-study mean-only scorer and original fit on the shared harness. V2 uses a different training set, model, cost projection and causal adaptation. Only the first-leg paired arm can change tacks directly using a two-branch forecast.')


@torch.inference_mode()
def run(suite,key,out,signature,cap,route):
    if suite=='leg':
        with patch.object(offshore,'new_controller',lambda *args:(MatchedV1(),None,None)):
            return offshore.run(PAIRS,out,key,cap,signature)
    with patch.object(base,'controller_for',lambda *args:(MatchedV1(),None)):
        return base.run(STUDY,out,key,cap,signature,route)


def launch(workers):
    config=protocol()
    archive_checks()
    path=OUT/'protocol.json'
    if path.exists():
        verify(read(path)==config,'Settings changed')
    else:
        write_json(path,config)
    signature=sha(path)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[]
        for suite,settings in config['suites'].items():
            for day,scenario in product(settings['days'],settings['scenarios']):
                key=day,scenario,'v1'
                out=OUT/suite
                if base.existing(out.joinpath(*key),key,signature) is None:
                    jobs.append(pool.submit(run,suite,key,out,signature,settings['cap'],settings['route']))
        for i,job in enumerate(as_completed(jobs),1):
            row=job.result()
            print(i,len(jobs),row['day'],row['scenario'],row['status'],row['elapsed_s'],row['reached'],
                  row['forecast_active'],row['decisions'],row['error'] or '',flush=True)
    verify(config==protocol(),'Runtime change')
    archive_checks()


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.pilot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        launch(args.workers)
