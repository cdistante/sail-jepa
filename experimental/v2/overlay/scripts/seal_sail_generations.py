"""Seal the direct matched experiment and the v1 weights as an add-on."""
from pathlib import Path
import json
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED
from scripts.compare_sail_generations import OUT,WEIGHT,sha,read,verify,protocol

def main():
    report=read(OUT/'audit.json')
    verify(report['verified'] and report['new_runs']==27 and report['linked_runs']==81,'Incomplete comparison')
    verify(sha('scripts/audit_sail_generations.py')==report['source_sha256'],'Verifier changed')
    verify(protocol()==read(OUT/'protocol.json'),'Settings changed')
    for f,h in report['files'].items():verify(sha(OUT/f)==h,'Evidence changed: '+f)
    items=[OUT/f for f in report['files']]
    items.extend([OUT/'audit.json',OUT/'SAIL-JEPA-v1-vs-v2.pdf',OUT/'README.md',
                  Path(WEIGHT['path']),OUT/'.pilot.lock'])
    items.extend(Path('scripts').glob('*sail_generations.py'))
    files={str(f):sha(f) for f in sorted(items)}
    verify(sum(Path(p).name=='trace.npz' for p in files)==27,'Missing raw trajectories')
    previous={f:sha(OUT.parent/f) for f in ('SAIL-JEPA-v2-overlay.zip','SAIL-JEPA-paired-tacks.zip')}
    seal=OUT/'artifact_manifest.json'
    seal.write_text(json.dumps(dict(parent_sha256=previous,sha256=files),indent=2)+'\n')
    path=OUT.parent/'SAIL-JEPA-v1-vs-v2.zip'
    tmp=path.with_suffix('.partial')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for f in [*items,seal]:z.write(f,str(f))
    with ZipFile(tmp) as z:
        verify(z.testzip() is None and len(z.namelist())==1+len(files),'ZIP inventory')
        for f,h in files.items():
            with z.open(f) as stream:
                verify(hashlib.file_digest(stream,'sha256').hexdigest()==h,f)
    tmp.replace(path)
    print(path,len(files)+1,round(path.stat().st_size/2**20,2),'MiB',sha(path))
if __name__=='__main__':main()
