"""Bundle the supplementary paired-tack comparison without changing v2 receipts."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from scripts.pilot_tack_pairs import DEFAULT as root, get_protocol, read, sha, verify

def main():
    report=read(root/'navigation/audit.json')
    verify(report['status']=='passed' and report['episodes']==45 and not report['smoke'],'Audited navigation required')
    verify(sha('scripts/audit_tack_pairs.py')==report['verifier_sha256'],'Verifier changed')
    verify(read(root/'navigation/protocol.json')==json.loads(json.dumps(get_protocol(root,21600))),'Protocol changed')
    for f,h in report['files'].items():
        verify(sha(root/'navigation'/f)==h,'Changed navigation file '+f)
    parent=root.parent/'study'
    data=read(root/'data/manifest.json')
    verify(sha(root/'data/plan.json')==data['plan_sha256'],'Changed input design')
    verify(sha(parent/'data/manifest.json')==read(root/'data/plan.json')['parent_manifest_sha256'],'Parent data mismatch')
    for name in ('train','validation','test'):
        batch=data['splits'][name]
        verify(batch['sha256']==sha(root/'data'/(name+'.npz')),name+' changed')
        original=read(parent/'data/manifest.json')['splits'][name]['records']
        verify([(r['group_id'],r['state_sha256']) for r in original]==
               [(r['group_id'],r['state_sha256']) for r in batch['records']], 'Parent issue-state mismatch')
    scores=read(root/'fit/held_out.json')
    verify(sha(root/'fit/fit.json')==scores['fit_sha256'] and
           sha(root/'fit/predictions.npz')==scores['predictions_sha256'],'Forecast receipt')
    verify((root/'unit-tests.log').read_text().strip().endswith('OK'),'Unit test result')
    items=[Path('docs/SAIL-JEPA-paired-tacks.md'),root/'unit-tests.log',root/'design.json',
           root/'SAIL-JEPA-paired-tacks.pdf']
    for d,pattern in (('world','paired_tack_*.py'),('tests','test_paired_tack*.py'),('scripts','*tack_pairs.py')):
        items.extend(Path(d).glob(pattern))
    for d in ('data','fit','navigation'):
        items.extend(p for p in (root/d).rglob('*') if p.is_file() and not p.is_symlink() and
                     (p.suffix in ('.md','.json','.npz','.csv','.pt') or p.name=='.pilot.lock'))
    items=sorted(set(items))
    verify(sum(p.name=='trace.npz' for p in items)==45,'Unexpected trace count')
    ledger=root/'artifact_manifest.json'
    checks={str(p):sha(p) for p in items}
    ledger.write_text(json.dumps(dict(parent_overlay_sha256=sha(root.parent/'SAIL-JEPA-v2-overlay.zip'),
                           scope='First leg only. Add to the original project and the v2 overlay. No raw weather or compiled dependencies.',
                           episodes=45,first_read='docs/SAIL-JEPA-paired-tacks.md',sha256=checks),indent=2)+'\n')
    out=root.parent/'SAIL-JEPA-paired-tacks.zip'
    tmp=out.with_suffix('.partial')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for f in [*items,ledger]:z.write(f,str(f))
    with ZipFile(tmp) as z:
        verify(z.testzip() is None and len(z.namelist())==1+len(checks),'ZIP CRC failure or missing file')
        for path,h in checks.items():
            with z.open(path) as f:
                verify(hashlib.file_digest(f,'sha256').hexdigest()==h,path+' checksum')
    tmp.replace(out)
    print(out,len(checks)+1,'files',round(out.stat().st_size/2**20,2),'MiB',sha(out))
if __name__=='__main__':main()
