"""Draw the route heat map using the archived matched.csv figure table."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
def read(n):
    with args.input.open(newline='') as f:return list(csv.DictReader(f))
navy='#18364D';gray='#455C6C';light='#D6E0E5';teal='#007566';red='#B1481C';purple='#635798';pale='#F0F5F7'
colors={'physical':navy,'jepa':teal,'supervised':red}
models=['physical','jepa','supervised']
labels=['Physical NMPC','SAIL-JEPA refit','Supervised refit']
markers=['o','D','s']
names={'naples_survey_12':'Naples Survey','naples_v2_return':'Naples Return','naples_8_8nm_round_trip':'Naples Round Trip','offshore_train_spokes':'Training Star','offshore_validation_spokes':'Validation Star','offshore_final_spokes':'Final Star','opencpn_001_003_test':'OpenCPN 001–003','opencpn_001_004_test':'OpenCPN 001–004','otranto_001_002_test':'Otranto 001–002','otranto_short_001_003_loop':'Otranto 001–003 Loop','otranto_short_test_loop':'Otranto Short Loop','otranto_survey_12':'Otranto Survey','otranto_v2_return':'Otranto Return','costiera':'Costiera','small route':'Small Route','Taranto':'Taranto'}
plt.rcParams.update({'font.size':9,'text.color':navy,'axes.labelcolor':navy,'axes.titlecolor':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':light,'axes.linewidth':.75,'axes.labelsize':9,'axes.titlesize':9.2,'axes.titleweight':'bold','xtick.labelsize':8,'ytick.labelsize':8,'xtick.color':gray,'ytick.color':gray,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42,'font.family':'DejaVu Sans','svg.fonttype':'none','savefig.facecolor':'white','mathtext.fontset':'dejavusans'})

def save(f,name):
    f.savefig(args.output, metadata=dict(Title="Matched route and departure comparison",CreationDate=None,ModDate=None))
    plt.close(f)
def tx(f,x,y,s,size=8.5,color=navy,bold=False,align='left',**kw):
    return f.text(x,y,s,ha=align,va='center',fontsize=size,color=color,fontweight='bold' if bold else 'normal',**kw)
def signed(v,p=2):
    return ('−' if v<0 else '+')+f'{abs(v):.{p}f}' if abs(v)>1e-10 else f'{0:.{p}f}'
def heatmap():
    row=read('matched.csv')
    idx={(r['route'],r['departure'],r['variant']):r for r in row}
    rr=sorted(names,key=names.get)
    cols=[(d,v) for d in ('2026-11-26','2026-12-01','2026-12-06') for v in ('nominal','weather_minus','hydrodynamics')]
    f=plt.figure(figsize=(5.31,4.84))
    a=f.add_axes([.285,.143,.705,.748]);a.set_xlim(0,9);a.set_ylim(16,0);a.axis('off')
    cn=LinearSegmentedColormap.from_list('relative',['#00685F','#9DD4C8','#F2F5F6','#F3B999','#9F371B'],N=511)
    for i,r in enumerate(rr):
        a.text(-.18,i+.5,names[r],fontsize=8.0,ha='right',va='center',color=navy)
        for j,(d,v) in enumerate(cols):
            q=idx[r,d,v]
            if int(q['joint']):
                t=100*(float(q['jepa_travel_s'])/float(q['physical_travel_s'])-1)
                col=cn(np.clip(.5+t/20,.0,1.));s=signed(t,1) if abs(t)>=.05 else '0.0';ink='white' if abs(t)>7 else navy
            else:
                col='#DFE3E8';s='/'.join(q[m+'_completed'] for m in models);ink='#354B5E'
            a.add_patch(Rectangle((j+.01,i+.018),.98,.964,facecolor=col,edgecolor='white',lw=.35))
            a.text(j+.5,i+.5,s,ha='center',va='center',color=ink,fontsize=7.9,fontweight='bold' if not int(q['joint']) else 'normal')
    for j in (3,6):a.axvline(j,color='white',lw=2.3)
    for j in range(9):a.text(j+.5,-.51,['Nom.','Weak','Drag'][j%3],ha='center',va='center',color=gray,fontsize=7.6)
    for j,day in enumerate(['26 Nov','1 Dec','6 Dec']):
        a.text(j*3+1.5,-1.47,day,ha='center',va='center',color=navy,fontsize=8.8,fontweight='bold')
        a.plot([3*j+.04,3*j+2.96],[-1,-1],lw=.95,color=navy,clip_on=False)
    tx(f,.01,.953,'Route',9.6,navy,True);tx(f,.01,.915,'JEPA vs physics',8.0,gray)
    tx(f,.012,.097,'Time change (%)',8.1,navy,True)
    ax=f.add_axes([.316,.088,.343,.023])
    ax.set_xlim(-10,10);ax.set_ylim(0,1)
    for i in range(100):ax.add_patch(Rectangle((-10+i*.2,0),.202,1,fc=cn(i/99),ec='none'))
    ax.set_xticks([-10,-5,0,5,10]);ax.set_xticklabels(['≤−10','−5','0','+5','≥+10']);ax.set_yticks([]);ax.tick_params(axis='x',pad=1.8)
    for sp in ax.spines.values():sp.set_visible(False)
    tx(f,.714,.103,'Teal = faster',8.2,teal,True);tx(f,.714,.069,'Orange = slower',8.2,red,True)
    tx(f,.012,.024,'Grey cells give completions for physics, JEPA and supervision (1, 3 and 3 runs).',7.9,gray)
    save(f,'route-heatmap')

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('data/matched.csv'))
    parser.add_argument('--output',type=Path,default=Path('route-heatmap.pdf'))
    args=parser.parse_args()
    heatmap()
