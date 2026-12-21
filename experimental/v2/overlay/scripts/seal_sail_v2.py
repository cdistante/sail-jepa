"""Portable project overlay from frozen study receipts. No uploads or v1 edits."""
from pathlib import Path
import argparse
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

def check(condition,message):
    if not condition:raise ValueError(message)
def read(path):return json.loads(path.read_text())
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    opt=parser.parse_args()
    root=opt.root
    comparison=read(root/'comparison.json')
    check(read(root/'causal_data_audit.json')['status']=='passed','Data audit')
    check('OK' in (root/'tests-all.log').read_text().splitlines()[-1],'Test status')
    for record in ['small','offshore']:
        check(comparison[record]['same_physical_trace_pairs']==9,'Physical controls')
    for exp in [root, root/'forward']:
        design=read(exp/'training/design.json')
        seal=read(exp/'training/fit_verified.json')
        check(seal['complete'] and len(seal['runs'])==10,'Model inventory')
        check(digest(exp/'training/design.json')==seal['design_sha256'],'Training settings')
        for p,h in design['sources'].items():
            check(digest(Path(p))==h,p)
        for group,v in design['inventory'].items():
            check(digest(exp/'data'/(group+'.npz'))==v['sha256'],group)
        for row in seal['runs']:
            arm=row['variant']+'_'+str(row['seed'])
            check(digest(exp/'training'/arm/'best.pt')==row['trained_sha256'],arm)
        for path in ['metrics','opportunities','projection_test','report']:
            check((exp/'evaluation'/(path+('.md' if path=='report' else '.json'))).is_file(),path)
    n=0
    for name in ['pilot','pilot-offshore','scaled','scaled-offshore']:
        p=root/name
        a=read(p/'audit.json')
        check(a['status']=='passed' and a['episodes']==45 and not a['smoke'],name)
        check(a['verifier_sha256']==digest(Path('scripts/audit_sail_v2_pilot.py')),'Verifier signature')
        check(digest(p/'audit.json')==comparison['receipts'][name+'/audit.json'],'Comparison receipt')
        for src,h in read(p/'protocol.json')['source_sha256'].items():check(digest(Path(src))==h,src)
        for f,h in a['file_sha256'].items():check(digest(p/f)==h,str(p/f))
        n+=a['episodes']
    check(n==180,'Pilot count')
    check((root/'SAIL-JEPA-v2.pdf').exists(),'Missing final report')
    check((root/'evaluation'/'phase_probe.json').exists(),'Missing phase diagnostic')
    phase=read(root/'evaluation'/'phase_probe.json')
    check(phase['script_sha256']==digest(Path('scripts/probe_sail_v2_phase.py')),'Phase probe drift')
    future=read(root/'future'/'manifest.json')
    wave=root/'wave-readout'
    scores=read(wave/'results.json')
    check(scores['sha256']==future['splits']['test']['sha256']==digest(root/'future'/'test.npz'),'Future test mismatch')
    check(scores['seal']==digest(wave/'fit.json'),'Wave fit mismatch')
    check(read(wave/'audit.json')['results_sha256']==digest(wave/'results.json'),'Wave results mismatch')
    for f,h in read(wave/'fit.json')['sources'].items():check(digest(Path(f))==h,f)
    for rec in read(wave/'fit.json')['models']:check(digest(wave/rec['head'])==rec['sha256'],'Readout receipt')
    sources=[Path('docs/SAIL-JEPA-v2.md')]
    for folder in ('world','scripts','tests'):
        sources.extend(Path(folder).glob('*sail*v2*.py'))
    out=root.parent/'SAIL-JEPA-v2-overlay.zip'
    ledger=root/'artifact_manifest.json'
    files=[*sources]
    # The frozen verifier obtains a shared lock even on a read-only replay.
    for folder in ('pilot','pilot-offshore','scaled','scaled-offshore'):
        lock=root/folder/'.pilot.lock'
        check(not lock.is_symlink() and lock.is_file() and lock.stat().st_size==0,'Unexpected lock contents')
        files.append(lock)
    for f in root.rglob('*'):
        if (f.is_file() and not f.is_symlink() and f!=ledger and 'checks' not in f.parts
                and f.suffix in ('.md','.pdf','.csv','.json','.npz','.pt','.log') and not f.name.startswith('.')):
            files.append(f)
    files=sorted(set(files))
    checks={str(p):digest(p) for p in files}
    manifest=dict(scope='Project overlay. Requires original repository, compiled Fossen graphs, route snapshots and marine archive for simulation. No external publication.',
                  first_read='docs/SAIL-JEPA-v2.md',groups=1560,branches=14040,
                  fits=20,pilot_episodes=n,projection_pairs=90,additional_groups=360,additional_branches=3240,wave_readouts=7,
                  route_test='One full short route and first-hour windows on one offshore route.',
                  sha256=checks)
    ledger.write_text(json.dumps(manifest,indent=2)+'\n')
    temp=out.with_suffix('.partial')
    with ZipFile(temp,'w',compression=ZIP_DEFLATED,compresslevel=5) as archive:
        for f in [*files,ledger]:archive.write(f,str(f))
    with ZipFile(temp) as archive:
        check(archive.testzip() is None,'ZIP CRC error')
        check(len(archive.namelist())==1+len(checks),'ZIP inventory')
        for name,h in checks.items():
            with archive.open(name) as f:check(hashlib.file_digest(f,'sha256').hexdigest()==h,name)
    temp.replace(out)
    print(out,len(files)+1,round(out.stat().st_size/2**20,1),'MiB',digest(out))
if __name__=='__main__':main()
