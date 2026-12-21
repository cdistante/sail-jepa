"""Install a verified independent replay while retaining the complete rejected trace."""
from scripts import sail_peer_reruns as runs
from scripts.sail_peer_all17 import now
from scripts.audit_sail_peer_rerun import check_repeat
from pathlib import Path
import argparse,fcntl,shutil

def main(folder):
    folder=folder.resolve()
    root=runs.ROOT.resolve()
    runs.require(folder.parent==root/'review','Unknown review directory')
    run=runs.read(folder/'run.json')
    k=tuple(run['case'])
    plan=runs.read(root/'plan.json')
    runs.require(runs.sha(root/'plan.json')==runs.sha(folder/'plan.json')==run['plan_sha256'],'Unknown plan')
    c,a=runs.eligible(plan)[k]
    status=runs.read(root/'status.json')
    runs.require(k[2] not in status['excluded_routes'] and k in {tuple(x['case']) for x in status['errors']}
          and k not in {tuple(x['case']) for x in status['running']},'Not a stopped, rejected run')
    source=runs.folder(c,a,folder)
    prior=runs.folder(c,a,runs.OLD)
    target=runs.folder(c,a,root)
    rejected=folder/'rejected'/target.relative_to(root)
    stage=folder/'admission-stage'
    verify=runs.read(folder/'result.json')
    proof=check_repeat(prior,source)
    runs.require(verify['verified'] and proof['arrays_checked']==13 and proof['prefix_exact']
                 and proof==verify['proof']==runs.read(source/'prefix_audit.json'),'Cannot verify independent replay')
    runs.require(not rejected.exists() and not stage.exists() and not (folder/'admitted.json').exists(),'Already processed')
    runs.require(runs.sha(target/'compact.npz')==run['rejected_sha256'],'Original changed')
    try:
        check_repeat(prior,target)
    except ValueError as exc:
        runs.require(str(exc)==run['rejection'],'Reason mismatch')
    else:
        raise RuntimeError('Never replace a passing trace')
    old,new=(runs.read(x/'result.json') for x in (target,source))
    runs.require(runs.sha(target/'protocol.json')==runs.sha(source/'protocol.json'),'Different protocol')
    rejected.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source,stage)
    runs.require(runs.sha(stage/'compact.npz')==proof['new_compact_sha256'],'Unverified copy')
    shutil.copy2(root/'plan.json',folder/'rejected/plan.json')
    target.rename(rejected)
    try:
        stage.rename(target)
        runs.require(proof==check_repeat(prior,target),'Readback failed')
    except BaseException:
        if target.exists():target.rename(stage)
        rejected.rename(target)
        raise
    record=dict(utc=now(),case=k,reason_for_selection='First fresh calculation reproducing the entire recorded prefix exactly. Selection was independent of arrival time.',
        failed_file=str(rejected.relative_to(root)),failed_sha256=run['rejected_sha256'],
        rejected_status=old['terminal'],rejected_time_s=old['elapsed_s'],rejected_wp=old['reached_waypoints'],
        admitted_file=str(target.relative_to(root)),admitted_sha256=proof['new_compact_sha256'],
        admitted_status=new['terminal'],admitted_time_s=new['elapsed_s'],admitted_wp=new['reached_waypoints'],
        proof=proof,admission_sha256=runs.sha(__file__))
    runs.write_json(folder/'admitted.json',record)
    print(record)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    opt=p.parse_args()
    with (opt.folder/'replay.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(opt.folder)
