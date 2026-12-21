"""One-stage weather sensitivity analysis. Separate work files. Never adjust a parent trajectory."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import Counter
import fcntl, shutil, sys, time, traceback
from scripts.sail_peer_reruns import (OLD,ROOT,make_plan,eligible as parent_eligible,execute,read,sha,write_json,
    folder,check_repeat,require,base,env)
from scripts.sail_peer_all17 import now

def run():
    start=now()
    scope=read(ROOT/'scope.json')
    scope_digest=sha(ROOT/'scope.json')
    excluded=set(scope['excluded_routes'])
    require(excluded=={'current_route/rotta_corfu_nord.gpx'},'Expected temporary Corfu exclusion')
    def eligible(plan):
        require(sha(ROOT/'scope.json')==scope_digest,'Selection changed during run')
        all_jobs=parent_eligible(plan)
        selected={k:v for k,v in all_jobs.items() if k[2] not in excluded}
        require(len(all_jobs)==scope['previous_eligible'] and len(selected)==scope['eligible'],'Rerun selection mismatch')
        return selected
    p=make_plan()
    replication=read(ROOT/'replication.json')
    require(replication['plan_sha256']==sha(ROOT/'plan.json') and
            {x['case'][3] for x in replication['trials'] if x['identical_steps']==30}==set(base.TRIO),'Missing prefix controls')
    print(now(),'16-route weather extension started. Excluded',sorted(excluded),flush=True)
    jobs=eligible(p);done={};running={};failures={};attempts=Counter()
    for k,(c,a) in jobs.items():
        path=folder(c,a,ROOT)
        if (path/'result.json').is_file():
            proof=check_repeat(folder(c,a,OLD),path)
            write_json(path/'prefix_audit.json',proof)
            done[k]=proof
    def status(phase):
        active=[]
        for k in running.values():
            c,a=jobs[k]
            f=folder(c,a,ROOT)/'progress.json'
            rec=read(f) if f.exists() else {}
            active.append(dict(case=k,cap_s=c['cap_s'],**{v:rec.get(v) for v in ['simulated_seconds','reached_waypoints','target_waypoints','wall_seconds','updated_utc']}))
        write_json(ROOT/'status.json',dict(phase=phase,started_utc=start,updated_utc=now(),
            scope_sha256=scope_digest,excluded_routes=sorted(excluded),included_episodes=scope['total'],
            parent_sealed=(OLD/'final_audit.json').exists(),parent_verified=read(OLD/'report.json')['verified_episodes'],
            eligible=len(jobs),verified_prefixes=len(done),added_waypoints=sum(v['added_waypoints'] for v in done.values()),
            outcomes=dict(Counter(v['terminal'] for v in done.values())),running=active,errors=list(failures.values()),
            free_gib=round(shutil.disk_usage(ROOT).free/2**30,1)))
    with ProcessPoolExecutor(max_workers=8) as pool:
        while True:
            sealed=(OLD/'final_audit.json').is_file()
            latest=eligible(p)
            require(jobs.keys() <= latest.keys(),'Verified parent eligibility regressed')
            jobs=latest
            # Reserve nearly all compute for the unmodified benchmark until it finishes.
            slots=8 if sealed else 2
            pending=[k for k in jobs if k not in done and k not in running.values() and k not in failures]
            def priority(k):
                c,a=jobs[k]
                resume=(folder(c,a,ROOT)/'progress.json').exists()
                return (not resume,-c['cap_s'],k[0],k[1],k[2],base.ARMS.index(a))
            for k in sorted(pending,key=priority)[:max(0,slots-len(running))]:
                running[pool.submit(execute,*jobs[k])]=k
                print(now(),'started',*k,flush=True)
            status('running')
            if not running:
                if sealed:break
                time.sleep(60);continue
            finished,_=wait(running,timeout=45,return_when=FIRST_COMPLETED)
            for fut in finished:
                k=running.pop(fut)
                try:
                    proof=fut.result()
                    require(proof['prefix_exact'],'Prefix discrepancy')
                    done[k]=proof
                    print(now(),'audited',len(done),'of',len(jobs),*k,proof['terminal'],proof['added_waypoints'],flush=True)
                except Exception:
                    attempts[k]+=1
                    fail=dict(case=k,error=traceback.format_exc(),utc=now(),attempt=attempts[k])
                    print(fail,flush=True)
                    if attempts[k]>=2:failures[k]=fail
    status('review_required' if failures else 'auditing')
    require(not failures and jobs.keys()==done.keys(),'Incomplete reruns. See status.json')
    require(read(OLD/'final_audit.json')['complete'] and len(jobs)==scope['eligible']
            and len(parent_eligible(p))==read(OLD/'report.json')['terminal_counts']['archive_censored'],'Parent count')
    require(make_plan()==p,'Inputs changed')
    ledger=[dict(case=k,**check_repeat(folder(c,a,OLD),folder(c,a,ROOT))) for k,(c,a) in jobs.items()]
    write_json(ROOT/'prefix_audit.json',ledger)
    from scripts.report_sail_peer_extension import report
    result=report(ROOT,force=True)
    require(result['complete'] and result['parent_retained']+len(ledger)==scope['total']
            and result['parent_retained']==scope['retained'],'Combined audit failed')
    files=['plan.json','scope.json','prefix_audit.json','replication.json','report.md','report.json']+[f.name for f in sorted(ROOT.glob('*.csv'))]
    write_json(ROOT/'final_audit.json',dict(complete=True,verified_utc=now(),episodes=scope['total'],reruns=len(ledger),
        retained=result['parent_retained'],parent_sha256=sha(OLD/'final_audit.json'),archive_sha256=sha(env.ARCHIVE/'manifest.json'),
        checksums={n:sha(ROOT/n) for n in files}))
    status('verified')
    print(now(),'verified',len(ledger),'reruns',flush=True)
if __name__=='__main__':
    with (ROOT/'queue.lock').open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
