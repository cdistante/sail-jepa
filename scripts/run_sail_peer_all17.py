"""One-shot execution queue for the closed-loop 17-route comparison.

The simulation process is restartable. Progress files never count as completed trials.
"""
from scripts.sail_peer_all17 import (ROOT,FULL,TRIO,ARMS,read,sha,write_json,require,design,now,folder,
                                      run_one,reuse_small)
import argparse,fcntl,sys,time,traceback,subprocess,os,shutil
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path

def key(c,a):return (c['day'],c['variant'],c['route'],a)
def pool_order(plan):
    """Serve the acute three-arm question first. Avoid leaving all long episodes to the tail."""
    def seconds(c):
        return min(c['cap_s'],plan['routes'][c['route']]['nominal_reference_seconds'])
    full=sorted([c for c in plan['cases'] if c['day']==FULL],key=seconds)
    held=[c for c in plan['cases'] if c['day']!=FULL and Path(c['route']).stem!='small route']
    rest=[a for a in ARMS if a not in TRIO]
    # Run an early live triplet plus the three lengthy Corfu controls immediately.
    for arms in (TRIO,rest):
        for c in [full[0],full[-1],*full[1:-1]]:
            for a in arms:yield c,a
    # In each held-date condition, dispatch the largest histories interleaved with shorter cases.
    for day in sorted({c['day'] for c in held}):
        day_cases=sorted([c for c in held if c['day']==day],key=lambda c:(seconds(c),c['route'],c['variant']))
        for arms in (TRIO,rest):
            tasks=deque(day_cases)
            i=0
            while tasks:
                c=tasks.pop() if i%4==0 else tasks.popleft()
                for a in arms:yield c,a
                i+=1

def refresh(force=False):
    # Isolate report errors from mission execution. Always repeat from disk at closure.
    cmd=[sys.executable,'-m','scripts.report_sail_peer_all17']
    if force:cmd.append('--force')
    with open(ROOT/'audit.log','a') as f:
        print(now(),flush=True,file=f)
        run=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=False)
    return run.returncode

def validated(c,a):
    path=folder(c,a)
    if not (path/'result.json').is_file():return False
    r=read(path/'result.json')
    require((r['start_utc'][:10],r['variant'],r['route'],r['test_arm'])==key(c,a),str(path))
    require(r['plan_sha256']==sha(ROOT/'plan.json') and r['episode_protocol_sha256']==sha(path/'protocol.json') and
            r['compact_sha256']==sha(path/'compact.npz'),str(path))
    return True

def entry(c,a):
    p=folder(c,a)/'progress.json'
    meta=dict(day=c['day'],variant=c['variant'],route=c['route'],test_arm=a,cap_s=c['cap_s'])
    if p.exists():
        r=read(p)
        meta.update({k:r.get(k) for k in ('simulated_seconds','reached_waypoints','target_waypoints','wall_seconds',
            'updated_utc','distance_to_waypoint_m','checkpoint_simulated_seconds')})
    return meta

def run(workers):
    frozen=design()
    start=now()
    replica=read(ROOT/'replication.json')
    require(replica['plan_sha256']==sha(ROOT/'plan.json') and
            replica['native_ledger_sha256']==sha(ROOT/'reuse_native/verified.json') and
            all(max(r['deltas'].values())<1.e-10 for r in replica['cases']),'Replication failed')
    reused=reuse_small(frozen)
    jobs=list(pool_order(frozen))
    expected={key(c,a) for c in frozen['cases'] for a in c['arms']}
    fresh={key(c,a) for c,a in jobs}
    require(len(jobs)==len(fresh)==len(expected)-reused==1127,'Incorrect job count')
    require(fresh.issubset(expected),'Unexpected jobs')
    queue=deque((c,a) for c,a in jobs if not validated(c,a))
    running={};fails=[];attempts=Counter()
    finished=frozen['expected']-len(queue)
    previous_report=0.;last_reported=None;last_status=0.
    print(now(),'launch',workers,'workers',len(queue),'jobs',finished,'already recorded',flush=True)
    def status(phase):
        write_json(ROOT/'status.json',dict(phase=phase,started_utc=start,updated_utc=now(),workers=workers,
            expected=frozen['expected'],finished=finished,small_route_reused=reused,queued=len(queue),
            errors=fails,running=[entry(c,a) for c,a in running.values()],plan_sha256=sha(ROOT/'plan.json'),
            free_gib=round(shutil.disk_usage(ROOT).free/2**30,1)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while queue or running:
            while queue and len(running)<workers:
                c,a=queue.popleft()
                running[pool.submit(run_one,c,a)]=(c,a)
            t=time.monotonic()
            if t-last_status>=15 or last_reported!=finished:
                status('running');last_status=t
            if (t-previous_report>=120 or (last_reported!=finished and t-previous_report>=12)):
                previous_report=t;last_reported=finished
                if refresh(): print(now(),'Audit pending. See audit.log',flush=True)
            ended,_=wait(running,timeout=10,return_when=FIRST_COMPLETED)
            for future in ended:
                c,a=running.pop(future)
                try:
                    result=future.result()
                    require(validated(c,a),'No verified result')
                    finished+=1
                    print(now(),finished,*key(c,a),result['terminal'],result['reached_waypoints'],
                          '/',result['target_waypoints'],result['elapsed_s'],'wall',round(result['wall_seconds'],1),flush=True)
                except Exception:
                    k=key(c,a);attempts[k]+=1
                    err=dict(case=list(k),attempt=attempts[k],utc=now(),traceback=traceback.format_exc())
                    print(err,flush=True)
                    if attempts[k]<2:queue.append((c,a))
                    else:fails.append(err)
    status('auditing')
    audit=refresh(force=True)
    ok=not fails and finished==frozen['expected'] and not audit and read(ROOT/'report.json')['complete']
    if ok:
        design()
        deliverables=['plan.json','report.md','report.json','paired.csv','routes.csv','waypoints.csv','episodes.csv',
                      'coverage.csv','roll.csv','paired-seeds.csv','replication.json','reuse_native/verified.json','coverage/native_coverage.json']
        write_json(ROOT/'final_audit.json',dict(complete=True,verified_utc=now(),episodes=finished,
                  checksums={n:sha(ROOT/n) for n in deliverables}))
    status('verified' if ok else 'review_required')
    print(now(),'end',finished,'verified' if ok else 'review_required',flush=True)
    return 0 if ok else 1

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--workers',type=int,default=8)
    n=args.parse_args().workers
    require(1<=n<=8,'worker count')
    with (ROOT/'queue.lock').open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(run(n))
