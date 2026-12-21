"""Exploratory amplitude sensitivity on the previously scored candidates, without refitting."""
import gzip,json
from pathlib import Path
import numpy as np
from scripts.report_sail_peer import ROOT,SEEDS,models
def score(x,true):
    a,b=np.triu_indices(9,1)
    assert np.min(np.abs(true[a]-true[b]))>1e-6
    p=x[a]-x[b]
    return np.mean(np.where(abs(p)<=1e-6,.5,(p*(true[a]-true[b])>0).astype(float)))*100
def sensitivity():
    with gzip.open(ROOT/'ranking/cases-ranks.json.gz','rt') as f:raw=json.load(f)['rows']
    records=[]
    for i,r in enumerate(raw):
        b=np.array(r['physical']);true=np.array(r['realized'])
        for seed in SEEDS:
            jf,sf=[r['results'][a+'_seed'+str(seed)] for a in ('jepa','supervised')]
            if not (jf['active'] and sf['active']): continue
            j,s=[np.array(d['loss_hat'])-b for d in (jf,sf)]
            w=min(np.ptp(j),np.ptp(s))
            assert w>0
            records.append(dict(row=i,route=r['route'],seed=seed,variant=r['variant'],span_j=np.ptp(j),span_s=np.ptp(s),
                physical=score(b,true),jepa=score(b+j,true),sup=score(b+s,true),equal_j=score(b+j*w/np.ptp(j),true),
                equal_s=score(b+s*w/np.ptp(s),true)))
    byseed={}
    for seed in [None]+SEEDS:
        z=[r for r in records if seed is None or seed==r['seed']]
        stats={k:float(np.mean([r[k] for r in z])) for k in ('physical','jepa','sup','equal_j','equal_s')}
        stats.update({k+'_median':float(np.median([r[k] for r in z])) for k in ('span_j','span_s')})
        stats['n']=len(z)
        byseed[str(seed or 'overall')]=stats
    print(byseed)
    gains=[]
    for r in raw:
        a=r['results']
        z=a['zero']['grid'];b=a['released']['grid']
        if b['idx']!=z['idx']:
            gains.append([r['route'],r['variant'],r['elapsed_s'],b['regret']-z['regret']])
    print('most favorable change',min(gains,key=lambda p:p[-1]),'total delta',sum(x[-1] for x in gains))
    (ROOT/'ranking'/'amplitude.json').write_text(json.dumps(dict(summary=byseed,changes=gains,records=records),indent=2))
if __name__=='__main__':sensitivity()
