"""Reproduce the five manuscript figures from the public summary tables. Requires NumPy and Matplotlib."""
import csv,json,shutil,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D
D=Path(__file__).resolve().parent
def read(n):
    with (D/'data'/n).open(newline='') as f:return list(csv.DictReader(f))
navy='#18364D';gray='#455C6C';light='#D6E0E5';teal='#007566';red='#B1481C';purple='#635798';pale='#F0F5F7'
colors={'physical':navy,'jepa':teal,'supervised':red}
models=['physical','jepa','supervised']
labels=['Physical NMPC','SAIL-JEPA refit','Supervised refit']
markers=['o','D','s']
names={'naples_survey_12':'Naples Survey','naples_v2_return':'Naples Return','naples_8_8nm_round_trip':'Naples Round Trip','offshore_train_spokes':'Offshore Training Star','offshore_validation_spokes':'Offshore Validation Star','offshore_final_spokes':'Offshore Final Star','opencpn_001_003_test':'OpenCPN 001–003','opencpn_001_004_test':'OpenCPN 001–004','otranto_001_002_test':'Otranto 001–002','otranto_short_001_003_loop':'Otranto 001–003 Loop','otranto_short_test_loop':'Otranto Short Loop','otranto_survey_12':'Otranto Survey','otranto_v2_return':'Otranto Return','costiera':'Costiera','small route':'Small Route','Taranto':'Taranto'}
plt.rcParams.update({'font.size':9,'text.color':navy,'axes.labelcolor':navy,'axes.titlecolor':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':light,'axes.linewidth':.75,'axes.labelsize':9,'axes.titlesize':9.2,'axes.titleweight':'bold','xtick.labelsize':8,'ytick.labelsize':8,'xtick.color':gray,'ytick.color':gray,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42,'font.family':'DejaVu Sans','svg.fonttype':'none','savefig.facecolor':'white','mathtext.fontset':'dejavusans'})
def save(f,name):
    f.savefig(D/(name+'.pdf'),metadata={'Title':name.replace('-',' ').title(),'Creator':'Matplotlib','CreationDate':None})
    f.savefig(D/(name+'.png'),dpi=220)
    plt.close(f)
    # Optional TrueType subsetting for older Matplotlib versions.
    if shutil.which('gs'):
        output=D/(name+'.pdf')
        temp=D/(name+'.subset.pdf')
        subprocess.run(['gs','-q','-dNOPAUSE','-dBATCH','-sDEVICE=pdfwrite','-dCompatibilityLevel=1.5','-dSubsetFonts=true','-dEmbedAllFonts=true','-sOutputFile='+temp.name,output.name],cwd=D,check=True)
        if temp.stat().st_size<output.stat().st_size:temp.replace(output)
        else:temp.unlink()
def clean(a,ticks=None):
    if ticks is not None:a.set_xticks(ticks)
    a.set_axisbelow(True);a.grid(axis='x',lw=.55,color=light)
    a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0,pad=6)
def tx(f,x,y,s,size=8.5,color=navy,bold=False,align='left',**kw):
    return f.text(x,y,s,ha=align,va='center',fontsize=size,color=color,fontweight='bold' if bold else 'normal',**kw)
def legend(f,y):
    hs=[Line2D([],[],color=colors[m],marker=mr,linestyle='None',markersize=5.6) for mr,m in zip(markers,models)]
    f.legend(hs,labels,frameon=False,loc='center',bbox_to_anchor=(.50,y),ncol=3,fontsize=8.6,handletextpad=.1,columnspacing=2.1,borderaxespad=0)
def signed(v,p=2):
    return ('−' if v<0 else '+')+f'{abs(v):.{p}f}' if abs(v)>1e-10 else f'{0:.{p}f}'
def cost():
    fixture=json.loads((D/'data/costiera_fixture.json').read_text())
    z=np.genfromtxt(D/'data/cost-surface.csv',delimiter=',',skip_header=1).reshape(21,31,5)
    line=np.genfromtxt(D/'data/cost-slice.csv',delimiter=',',skip_header=1)
    f=plt.figure(figsize=(7.1,4.35))
    cn=LinearSegmentedColormap.from_list('cost',[teal,'#8BC6B9','#F4F4E9','#E7AB71','#9F3F25'])
    for i,desc in enumerate(['(a)  Physical cost','(b)  Fitted correction','(c)  Combined cost']):
        x0=-.001+i*.334
        a=f.add_axes([x0,.503,.302,.44],projection='3d')
        a.view_init(49,118)
        zval=z[:,:,2+i].copy()
        if i==1:zval*=1000
        zlim=(-25,25) if i==1 else (-.60,.45)
        a.plot_surface(z[:,:,0],z[:,:,1],zval,cmap=cn,norm=Normalize(*zlim),rstride=1,cstride=1,linewidth=.17,edgecolor='#647E82',antialiased=True,shade=False)
        a.set_box_aspect((1.1,1,.67))
        a.set_xticks([-2,5,12]);a.set_yticks([10,12.5,15]);a.set_yticklabels(['10','12.5','15']);a.set_zlim(zlim)
        a.set_zticks([-20,0,20] if i==1 else [-.5,0,.4])
        a.tick_params(axis='both',labelsize=7.6,pad=-2.3)
        a.tick_params(axis='z',labelsize=7.4,pad=-3.3)
        for ax in (a.xaxis,a.yaxis,a.zaxis):
            ax.set_pane_color((.96,.97,.98,1))
            ax._axinfo['grid'].update(color='#D6E0E5',linewidth=.45)
        tx(f,x0+.164,.96,desc+(' × 10³' if i==1 else ''),9.2,navy,True,'center')
        tx(f,x0+.083,.486,'Rudder (°)',7.8,gray,False,'center')
        tx(f,x0+.267,.486,'Flap (°)',7.8,gray,False,'center')
    f.add_artist(Line2D([.016,.983],[.463,.463],color=light,lw=.8,transform=f.transFigure))
    tx(f,.02,.414,'(d)  Rudder choice at the upper flap limit (15°)',9.3,navy,True)
    a=f.add_axes([.096,.137,.485,.221])
    for co,style,name,col in [(2,'--','Physical',navy),(4,'-','Combined',teal)]:
        a.plot(line[:,0],1000*(line[:,co]+.574),ls=style,lw=1.6,color=col,label=name)
        i=np.argmin(line[:,co]);a.scatter(line[i,0],1000*(line[i,co]+.574),s=24,c=col,zorder=4,edgecolors='white',linewidth=.6)
    a.set_xlim(3.6,5.7);a.set_ylim(.48,7.20)
    a.set_xticks([3.6,4.0,4.4,4.8,5.2,5.6]);a.set_yticks([1,3,5,7]);a.grid(axis='y',lw=.55,color=light)
    a.set_xlabel('Rudder angle (°)',labelpad=2);a.set_ylabel('10³ (cost + 0.574)',labelpad=3,fontsize=8.2)
    a.legend(loc='upper center',frameon=False,ncol=2,fontsize=7.6,handlelength=1.5,columnspacing=1.3,handletextpad=.5,borderaxespad=.12)
    tx(f,.639,.394,'Two logged solutions',9.1,navy,True)
    tx(f,.639,.333,'Rudder',8.4,gray);tx(f,.968,.333,'4.31°  →  4.98°',8.6,navy,True,'right')
    for j,(lab,val) in enumerate(zip(['Δ physical cost','Δ correction','Δ combined cost'],fixture['delta_on_minus_off'])):
        tx(f,.639,.268-.065*j,lab,8.35,gray if j<2 else teal,j==2);tx(f,.968,.268-.065*j,signed(val,6),8.35,navy if j<2 else teal,j==2,'right')
    tx(f,.639,.066,'Cost on minus cost off',7.9,gray)
    save(f,'cost-landscape')
def prediction():
    rows=read('prediction.csv')
    g=[x for x in read('geography.csv') if x['group']=='all']
    f=plt.figure(figsize=(7.1,3.54));legend(f,.944)
    settings=[
        ('(a)  Position RMSE at 20 s (m)', '384 held-out windows  ·  lower is better',[float(r['position_rmse_m']) if r['position_rmse_m'] else None for r in rows],(0,16),[0,4,8,12,16]),
        ('(b)  Command concordance (%)','408 states  ·  higher is better',[float(r['concordance_pct']) for r in rows],(88,99),[88,90,92,94,96,98]),
        ('(c)  Concordance after rescaling (%)','1,127 shared state–seed acceptances',[float(r['common_rescaled_concordance_pct']) for r in rows],(88,99),[88,90,92,94,96,98]),
        ('(d)  Mission completion (%)','144 cases  ·  higher is better',[float(r['completion_pct']) for r in g],(80,90),[80,82,84,86,88,90])]
    for k,(title,desc,vals,lim,ticks) in enumerate(settings):
        x=.047+.495*(k%2);y=.53-.43*(k//2)
        tx(f,x-.026,y+.321,title,9.45,navy,True)
        tx(f,x-.026,y+.256,desc,8.1,gray)
        a=f.add_axes([x,y,.411,.205]);clean(a,ticks);a.set_xlim(lim);a.set_ylim(-.48,2.52);a.set_yticks([])
        for j,(v,m) in enumerate(zip(vals,models)):
            if v is None:
                a.text(.15,2-j,'Refits only',color=gray,fontsize=7.8,va='center');continue
            a.scatter(v,2-j,c=colors[m],s=28,marker=markers[j],edgecolors='white',linewidth=.5,zorder=3)
            a.annotate(f'{v:.2f}',(v,2-j),xytext=(6,0),textcoords='offset points',color=colors[m],va='center',fontsize=8.5,fontweight='bold')
    save(f,'prediction-control')
def heatmap():
    row=read('matched.csv')
    idx={(r['route'],r['departure'],r['variant']):r for r in row}
    rr=sorted(names,key=names.get)
    cols=[(d,v) for d in ('2026-11-26','2026-12-01','2026-12-06') for v in ('nominal','weather_minus','hydrodynamics')]
    f=plt.figure(figsize=(7.1,5.45))
    a=f.add_axes([.285,.143,.705,.748]);a.set_xlim(0,9);a.set_ylim(16,0);a.axis('off')
    cn=LinearSegmentedColormap.from_list('relative',['#00685F','#9DD4C8','#F2F5F6','#F3B999','#9F371B'],N=511)
    for i,r in enumerate(rr):
        a.text(-.18,i+.5,names[r],fontsize=8.4,ha='right',va='center',color=navy)
        for j,(d,v) in enumerate(cols):
            q=idx[r,d,v]
            if int(q['joint']):
                t=100*(float(q['jepa_travel_s'])/float(q['physical_travel_s'])-1)
                col=cn(np.clip(.5+t/20,.0,1.));s=signed(t,1) if abs(t)>=.05 else '0.0';ink='white' if abs(t)>7 else navy
            else:
                col='#DFE3E8';s='/'.join(q[m+'_completed'] for m in models);ink='#354B5E'
            a.add_patch(Rectangle((j+.01,i+.018),.98,.964,facecolor=col,edgecolor='white',lw=.35))
            a.text(j+.5,i+.5,s,ha='center',va='center',color=ink,fontsize=7.7,fontweight='bold' if not int(q['joint']) else 'normal')
    for j in (3,6):a.axvline(j,color='white',lw=2.3)
    for j in range(9):a.text(j+.5,-.51,['Nom.','Weak','Drag'][j%3],ha='center',va='center',color=gray,fontsize=8)
    for j,day in enumerate(['26 Nov','1 Dec','6 Dec']):
        a.text(j*3+1.5,-1.47,day,ha='center',va='center',color=navy,fontsize=9.4,fontweight='bold')
        a.plot([3*j+.04,3*j+2.96],[-1,-1],lw=.95,color=navy,clip_on=False)
    tx(f,.01,.953,'Route',9.6,navy,True);tx(f,.01,.915,'SAIL-JEPA vs physical NMPC',8.0,gray)
    tx(f,.012,.097,'Passage time change (%)',8.6,navy,True)
    ax=f.add_axes([.316,.088,.343,.023])
    ax.set_xlim(-10,10);ax.set_ylim(0,1)
    for i in range(100):ax.add_patch(Rectangle((-10+i*.2,0),.202,1,fc=cn(i/99),ec='none'))
    ax.set_xticks([-10,-5,0,5,10]);ax.set_xticklabels(['≤−10','−5','0','+5','≥+10']);ax.set_yticks([]);ax.tick_params(axis='x',pad=1.8)
    for sp in ax.spines.values():sp.set_visible(False)
    tx(f,.714,.103,'Teal = faster',8.2,teal,True);tx(f,.714,.069,'Orange = slower',8.2,red,True)
    tx(f,.012,.024,'Grey cells show arrivals out of 1 / 3 / 3 runs for physical NMPC / SAIL-JEPA / supervised.',8.15,gray)
    save(f,'route-heatmap')
def geo():
    g=read('geography.csv')
    f=plt.figure(figsize=(7.1,3.54));legend(f,.944)
    tx(f,.272,.842,'(a)  Completion (%)',9.4,navy,True)
    tx(f,.65,.842,'(b)  Travel time vs physics (%)',9.4,navy,True)
    for k in range(2):
        a=f.add_axes([.294+k*.375,.168,.294,.609])
        clean(a)
        a.set_ylim(-.54,2.53);a.set_yticks([])
        if k==0:a.set_xlim(80,92.5);a.set_xticks([80,84,88,92])
        else:a.set_xlim(-1.35,2.94);a.set_xticks([-1,0,1,2]);a.axvline(0,color=gray,lw=.7)
        for y in (.5,1.5):a.axhline(y,color=light,lw=.75)
        for j,(grp,lab) in enumerate(zip(['fitting_or_selection','outside','all'],['Fit or selection','Outside both','All routes'])):
            s=[r for r in g if r['group']==grp]
            base=float(s[0]['time_h'])
            if k==0:
                x=.012;y=.168+.609*(2-j+.54)/3.07
                tx(f,x,y+.027,lab,9.0,navy,True)
                tx(f,x,y-.029,f"{s[0]['routes']} routes  ·  {s[0]['joint']}/{s[0]['cases']} joint",8,gray)
            for i,(r,m) in enumerate(zip(s,models)):
                y=2-j+(.24-i*.24)
                v=(float(r['time_h'])/base-1)*100 if k else float(r['completion_pct'])
                a.scatter(v,y,s=25,marker=markers[i],c=colors[m],edgecolors='white',linewidth=.45,zorder=3)
                a.annotate(signed(v) if k else f'{v:.2f}',(v,y),xytext=(5,0),textcoords='offset points',ha='left',va='center',color=colors[m],fontsize=8)
    tx(f,.012,.038,'Only joint arrivals enter time comparisons. Positive values indicate longer passage times.',8.25,gray)
    save(f,'geographic-transfer')
def sensitivity():
    g=read('sensitivity.csv')
    rr=sorted(g[1:],key=lambda r:names[r['omitted']])
    rr=[g[0]]+sorted(rr,key=lambda r:-max(abs(float(r[k])-float(g[0][k])) for k in ['jepa_vs_physical_pct','jepa_vs_supervised_pct']))
    f=plt.figure(figsize=(7.1,4.96))
    tx(f,.011,.957,'Omitted route',9,navy,True)
    tx(f,.298,.957,'Joint',8.5,gray,True,'right')
    for k,(ref,title,color) in enumerate([('physical','(a)  vs physical NMPC',navy),('supervised','(b)  vs supervised refit',red)]):
        col='jepa_vs_'+ref+'_pct'
        x=.319+k*.341
        a=f.add_axes([x,.124,.301,.795])
        tx(f,x,.957,title,9,navy,True)
        a.set_ylim(16.5,-.5);a.set_xlim(-2.20,1.48);a.set_yticks([])
        a.axhspan(-.5,.5,color='#E7EFF2',zorder=-1)
        clean(a,[-2,-1.5,-1,-.5,0,.5,1]);a.axvline(0,color=gray,lw=.75)
        a.axvline(float(g[0][col]),ls=(0,(3,3)),color=teal,lw=.8)
        for i,r in enumerate(rr):
            if k==0:
                a.text(-1.02,i,names.get(r['omitted'],'None'),transform=a.get_yaxis_transform(),ha='left',va='center',fontsize=8.25,color=navy,fontweight='bold' if i==0 else 'normal',clip_on=False)
                a.text(-.07,i,r['joint'],transform=a.get_yaxis_transform(),ha='right',va='center',fontsize=8,color=gray,clip_on=False)
            v=float(r[col]);ink=color if i else teal
            a.plot((0,v),(i,i),color=ink,lw=.85,alpha=.72)
            a.scatter(v,i,c=ink,s=17 if i else 24,marker='o' if i else 'D',edgecolors='white',linewidth=.45,zorder=3)
            a.annotate(signed(v),(v,i),xytext=(-5 if v<0 else 5,0),textcoords='offset points',ha='right' if v<0 else 'left',va='center',fontsize=7.65,color=ink,fontweight='bold' if not i else 'normal',bbox=dict(facecolor='white' if i else '#E7EFF2',edgecolor='none',pad=.12))
    tx(f,.012,.028,'SAIL-JEPA passage time change (%)    ·    Negative is faster. Dashed lines show all 16 routes.',8.3,gray)
    save(f,'route-sensitivity')
if __name__=='__main__':
    cost();prediction();heatmap();geo();sensitivity()
