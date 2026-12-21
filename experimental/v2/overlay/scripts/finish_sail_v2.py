"""One-off sequential, resumable execution of the recorded v2 pilot protocol."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    def run(module,*options):
        print('Running',module,*options,flush=True)
        subprocess.run([sys.executable,'-u','-m','scripts.'+module,*map(str,options)],check=True)
    params=['--root',args.root,'--workers',args.workers]
    for folder,module,options in [
            ('pilot','pilot_sail_v2',[]),
            ('scaled','compare_sail_v2_projection',['small']),
            ('pilot-offshore','pilot_sail_v2',['--offshore']),
            ('scaled-offshore','compare_sail_v2_projection',['offshore'])]:
        run(module,*params,*options)
        run('audit_sail_v2_pilot','--pilot',args.root/folder)
        if folder=='scaled':
            run('summarize_sail_v2','--root',args.root,'--small-only')
    run('summarize_sail_v2','--root',args.root)
if __name__=='__main__':main()
