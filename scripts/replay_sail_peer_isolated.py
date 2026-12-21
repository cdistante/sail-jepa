"""Fresh, independent execution of a failed repeat, with no reads of its result cache."""
from scripts import sail_peer_reruns as runs
from scripts.audit_sail_peer_rerun import check_repeat
from scripts.sail_peer_all17 import now
from pathlib import Path
from unittest.mock import patch
from argparse import ArgumentParser
import fcntl, shutil, traceback

def execute(case, root):
    full=runs.ROOT
    p=runs.make_plan()
    scope=runs.read(full/'scope.json')
    runs.require(case[2] not in scope['excluded_routes'],'Excluded route')
    items=runs.eligible(p)
    c,a=items[tuple(case)]
    source=runs.folder(c,a,full)
    prior=runs.folder(c,a,runs.OLD)
    target=runs.folder(c,a,root)
    runs.require(source!=target and source.exists() and (source/'result.json').is_file(),
                 'Prior result required')
    failed=runs.read(source/'result.json')
    runs.require(runs.sha(source/'compact.npz')==failed['compact_sha256'],'Failed repeat changed')
    try:
        check_repeat(prior,source)
    except ValueError as exc:
        reason=str(exc)
    else:
        raise ValueError('Refusing to rerun a case that already verified')
    root.mkdir(exist_ok=True,parents=True)
    file=root/'plan.json'
    if not file.exists():shutil.copyfile(full/'plan.json',file)
    runs.require(runs.sha(file)==runs.sha(full/'plan.json'),'Plan drift')
    stamp=root/'run.json'
    if not stamp.exists():
        runs.write_json(stamp,dict(case=case,started=now(),source=str(source),rejection=reason,
                    rejected_sha256=failed['compact_sha256'],plan_sha256=runs.sha(file),
                    isolated_runner_sha256=runs.sha(__file__)))
    rec=runs.read(stamp)
    runs.require(tuple(rec['case'])==tuple(case) and rec['isolated_runner_sha256']==runs.sha(__file__),'Rerun identity')
    with (root/'replay.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            print(now(), 'Independent rerun',case,reason,flush=True)
            with patch.object(runs,'ROOT',root):
                proof=runs.execute(c,a)
            runs.require(proof==check_repeat(prior,target),'Readback disagreement')
            runs.write_json(root/'result.json',dict(utc=now(),verified=True,proof=proof))
            print(now(),proof,flush=True)
        except Exception:
            runs.write_json(root/'rejection.json',dict(utc=now(),failure=traceback.format_exc()))
            raise

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('case',nargs=4)
    args=p.parse_args()
    execute(args.case,args.root)
