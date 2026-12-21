"""Recompute the original-window 16-route tables directly from the signed-off parent data."""
import csv,json
from collections import Counter
from datetime import datetime,timezone
from scripts.report_sail_peer_extension import ORIGINAL, ROOT, panels, scoped_selection,load
from scripts import report_sail_peer_all17 as core
from pathlib import Path
out=ROOT/'baseline-16'
def original_subset():
    audit=load(ORIGINAL/'final_audit.json')
    core.check(audit['complete'] and all(core.sha(ORIGINAL/file)==h for file,h in audit['checksums'].items()),'Invalid parent')
    plan=load(ORIGINAL/'plan.json')
    excluded=load(ROOT/'scope.json')['excluded_routes']
    out.mkdir(exist_ok=True,parents=True)
    data={}
    for name in ['paired','paired-seeds','episodes','coverage','waypoints','roll','routes']:
        with (ORIGINAL/(name+'.csv')).open(newline='') as f:
            data[name]=[x for x in csv.DictReader(f) if x['route'] not in excluded]
        core.export(out/(name+'.csv'),data[name])
    pairs,ledger,scope=scoped_selection(ROOT,plan,plan,{tuple(x[k] for k in ('day','variant','route','arm')):x for x in data['episodes']})
    def parse(k,v):
        if k in ('cohort','day','variant','route','panel'):return v
        if not v:return None
        if v in ['True','False']:return v=='True'
        return int(v) if v.lstrip('-').isdigit() else float(v)
    parsed=[{k:parse(k,v) for k,v in x.items()} for x in data['paired']]
    cases=[x[0] for x in pairs]
    cohorts,routes,conditions=panels(parsed,cases)
    core.check(len(ledger)==1120 and len(data['waypoints'])==8400 and len(cases)==160,'Bad selection')
    core.check(sum(c['paired_cases'] for c in conditions)==160,'Unmatched panel')
    for v in conditions:core.check(v['paired_cases']==16,'Missing route')
    result=dict(**scope,updated_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),complete=True,
                plan_sha256=core.sha(ORIGINAL/'plan.json'),audit_sha256=core.sha(Path(__file__)),
                parent_audit_sha256=core.sha(ORIGINAL/'final_audit.json'),archive_end_utc=plan['archive_end_utc'],
                verified_episodes=len(ledger),pending_episodes=0,audit_errors=[],statuses={'verified':len(ledger)},
                terminal_counts=dict(Counter(x['terminal'] for x in ledger.values())),cohorts=cohorts,launch_conditions=conditions)
    core.write(out/'report.json',json.dumps(result,indent=2,allow_nan=False)+'\n')
    info="## Scope of the original-window comparison\n\nCorfu North was excluded after the simulations began. The original 17-route audit is preserved. These tables cover 16 routes with 120 targets and use the weather archive ending on 6 December 2026 at 23 UTC. The longer-window sensitivity analysis is separate.\n\n"
    core.write(out/'report.md',core.brief(result,routes).replace('## Matched outcomes',info+'## Matched outcomes',1))
    core.write(out/'plan.json',json.dumps({**plan,'cases':cases,'routes':{k:v for k,v in plan['routes'].items() if k not in excluded},'expected':1120,
               'note':'Reporting view only. Episode identities are tied to the original 17-route plan.'},indent=2)+'\n')
    print(result['terminal_counts'])
    for k,v in cohorts['held_dates']['all_seeds']['models'].items():print(k,v['completed'],v['reached_waypoints'],v['pooled_time_s']/3600,v['native_rms_roll_deg'])
if __name__=='__main__': original_subset()
