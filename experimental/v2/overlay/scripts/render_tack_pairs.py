"""First-leg tactical comparison for the paired-tack add-on. Requires ReportLab."""
import sys
import json
from pathlib import Path
from statistics import mean
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

D=Path(sys.argv[1])
W,H=860,590
for tag,file in [('R','DejaVuSans'),('B','DejaVuSans-Bold'),('S','DejaVuSerif')]:
    pdfmetrics.registerFont(TTFont(tag,'/usr/share/fonts/truetype/dejavu/'+file+'.ttf'))
navy='#10324A'
ink='#183848'
muted='#506D7C'
teal='#007669'
copper='#A64B24'
sky='#296996'
fog='#EEF4F6'
sea='#E1F3EE'
line='#CAD9DC'
white='#FFFFFF'
file=D/'SAIL-JEPA-paired-tacks.pdf'
file.parent.mkdir(exist_ok=True,parents=True)
cv=Canvas(str(file),pagesize=(W,H))
cv.setAuthor('SAIL-JEPA research project')
cv.setTitle('SAIL-JEPA v2 | Paired tack forecasts and first-leg trials')
def read(name):return json.loads((D/name).read_text())
def width(s,f,size):return pdfmetrics.stringWidth(str(s),f,size)
def txt(x,y,s,size=10,f='R',col=ink,align='l',limit=None):
    s=str(s)
    if limit is not None and width(s,f,size)>limit:
        size*=limit/width(s,f,size)
        if size<7.7:raise ValueError((s,size,limit))
    w=width(s,f,size)
    x=x if align=='l' else x-w if align=='r' else x-w/2
    if x < 12 or x+w>W-12:raise ValueError(('margin',s,x,w))
    cv.setFillColor(HexColor(col));cv.setFont(f,size);cv.drawString(x,H-y,s)
def area(x,y,w,h,col,r=0):
    cv.setFillColor(HexColor(col))
    cv.roundRect(x,H-y-h,w,h,r,fill=1,stroke=0)
def rule(x1,y1,x2,y2,c=line,w=.8):
    cv.setStrokeColor(HexColor(c));cv.setLineWidth(w);cv.line(x1,H-y1,x2,H-y2)
def arrow(x1,y,x2,c=muted):
    rule(x1,y,x2,y,c,1.3);rule(x2-4,y-3,x2,y,c,1.3);rule(x2-4,y+3,x2,y,c,1.3)
def para(x,y,s,w=782,size=10.4,leading=15,col=ink):
    row=''
    for word in s.split():
        trial=(row+' '+word).strip()
        if width(trial,'R',size)>w:
            txt(x,y,row,size,col=col);row=word;y+=leading
        else:row=trial
    if row:txt(x,y,row,size,col=col)
    return y
def head(n,tag,title,subtitle):
    area(0,0,W,5,teal)
    txt(37,32,'SAIL-JEPA    /    V2',10,'B',teal)
    txt(822,32,tag.upper(),9.2,'B',muted,'r')
    rule(37,43,823,43)
    txt(36,80,title,26,'S',navy,limit=784)
    para(38,102,subtitle,size=10.6,leading=14,col=muted)
    rule(37,554,823,554)
    txt(37,573,'I-BOAT    /    FOSSEN 6-DOF SIMULATION                                      19 DEC 2026    /    RESEARCH PROTOTYPE',8,'B',muted)
    txt(823,573,f'{n:02d}    /    03',9,'B',teal,'r')
def sub(y,label,x=38):txt(x,y,label,13,'B',navy)
def note(y,label,s,h=66):
    area(37,y,786,h,fog,5); area(37,y,4,h,teal)
    txt(51,y+19,label,10.5,'B',teal)
    if para(51,y+36,s,758,9.8,13.2)>y+h-5:raise ValueError(('note height',s))
def table(y,headers,widths,rows,d=23,bold=(),size=10):
    widths=[w*786/sum(widths) for w in widths]
    for i,r in enumerate([headers,*rows]):
        yy=y+i*d
        area(37,yy,786,d,navy if i==0 else sea if i-1 in bold else fog if i%2==1 else white)
        x=37
        for j,(cell,w) in enumerate(zip(r,widths,strict=True)):
            style='B' if not i or i-1 in bold else 'R'
            txt(x+w-8 if j else x+8,yy+d*.5+3.4,cell,size if i else 9,style,
                white if not i else teal if i-1 in bold else ink,'r' if j else 'l',w-15)
            x+=w
    rule(37,y+d*(len(rows)+1),823,y+d*(len(rows)+1))
def fmt(x,n=2):
    if x is None:return 'n/a'
    return f'{x:,.{n}f}'

import numpy as np
import xml.etree.ElementTree as ET
import csv
design=read('design.json')
fit=read('fit/held_out.json')
cal=read('fit/calibration.json')
sel=read('fit/fit.json')
route=Path('runs/sail-jepa-final-20261210/missions/nominal/route_snapshot/experiments/routes/offshore_final_spokes.gpx')
raw=ET.parse(route).findall('.//{*}rte/{*}rtept')[:2]
ll=np.array([(float(p.attrib['lat']),float(p.attrib['lon'])) for p in raw])
goal=(ll[1]-ll[0])*111320.*[1.,np.cos(np.radians(ll[0,0]))]
bearing=goal/np.linalg.norm(goal)
normal=np.array([-bearing[1],bearing[0]])
names={'features':'Directional features','physical':'Physical NMPC','supervised':'Supervised','jepa':'SAIL-JEPA',
       'supervised_pair':'Supervised + paired advice','jepa_pair':'SAIL-JEPA + paired advice'}
head(1,'Tactical addendum   /   prediction','Which tack gives more progress?',
     'The first tactical head learned a single continuation. The new head compares two headings, one on each side of the wind, from the same simulated state. The original encoders stay frozen.')
for x,number,descr in [(38,sel['groups']['train']['valid_pairs'],'usable training pairs'),(300,sel['groups']['validation']['valid_pairs'],'usable validation pairs'),(570,fit['inventory']['valid_pairs'],'usable test pairs')]:
    txt(x,161,fmt(number,0),24,'B',teal)
    txt(x,182,descr,11,'B',ink)
para(38,208,'A 3 × 3 physical controller tracks each requested heading under matched conditions. Targets are displacements at 90, 300 and 600 s. All pairs passed the physical checks. In 48 of 360 test branches the final heading missed the request by more than 45°.',size=10.4)
sub(259,'Ten-minute forecasts on held-out histories')
rows=[]
for arm in ('features','supervised','jepa'):
    row=next(r for r in fit['rows'] if r['condition']=='all' and r['horizon_s']==600 and r['arm']==arm)
    rows.append([names[arm],fmt(row['position_rmse_m'],1),fmt(row['pair_progress_rmse_m'],1),fmt(row['agreement_pct'],1),
                 fmt(row['separated_pct'],1),fmt(row['mean_regret_m'],1),fmt(cal[arm]['confidence']*100,1)])
table(274,['Encoder','Position, m','Gap, m','All, %','≥24 m, %','Regret, m','Validation, %'],
    [181,102,90,81,91,97,102],rows,23,(2,))
para(38,385,f"Position and gap are RMSE in metres. Gap measures the error in the progress difference. Agreement covers all non-tied pairs and a subset of {row['separated_groups']} with at least 24 m separation. Regret is the mean progress lost by choosing the predicted winner.",size=10.1,leading=14,col=muted)
sub(434,'How the advice enters the controller')
para(38,456,'At each eligible decision the controller compares the remaining distances for the two predicted positions. It adds half the mean distance beyond 80% of the corridor half-width at the three horizons. The alternative must improve this score by 24 m after weighting by the validation agreement.',size=10.2,leading=14)
note(489,'Directional features alone give the highest test agreement',
     'The gate requires 70% agreement on at least 30 validation pairs separated by 24 m or more. Dwell, forward speed, chart, depth, waypoint and coverage checks still apply to every suggested switch.',55)
cv.showPage()
if not (D/'navigation/audit.json').exists():
    cv.save()
    sys.exit()

data=read('navigation/audit.json')
assert not data['smoke'] and data['episodes']==45
allarms=data['all_arms']
arms=allarms['arms']
head(2,'Offshore Final Star   /   first leg','What changes before the first waypoint?',
    'Five controllers start at 02:30 UTC on 7, 12 and 18 December 2026. Each date includes three conditions. Each trial ends within 40 m of the first waypoint or after six hours. All five controllers time out in the same four conditions.')
rows=[]
for a in design['arms']:
    r=arms[a]
    rows.append([names[a],str(r['completions'])+'/9',fmt(r['paired_time_s']/3600 if r['paired_time_s'] is not None else None,2),
                 fmt(r['roll_rms_deg'],3),fmt(r['roll_peak_deg']),fmt(r['roll_above10_s'],1),
                 fmt(r['all_tack_switches'],0),fmt(r['interventions'],0)])
table(137,['Controller','WP','Time, h','RMS, °','Peak, °','>10°, s','Switches','Advised'],
      [238,55,83,84,86,87,87,76],rows,22,(4,),9.6)
para(38,288,f"Time sums the {allarms['joint_arrivals']} cases completed by all five controllers. Roll uses the common observed interval in each case. Switches cover full observations. Advised counts accepted model proposals within those switches.",size=9.8,leading=13,col=muted)
sub(333,'Effect of adding the two-heading forecast within each model')
rows=[]
for a in ('supervised','jepa'):
    g=data['within_family'][a]
    r,s=g['arms'][a],g['arms'][a+'_pair']
    comp=[v for v in data['contrasts'] if v['family']==a]
    diffs=[v['time_delta_s'] for v in comp if v['both_arrived']]
    wins='/'.join(str(sum(fn(q) for q in diffs)) for fn in (lambda x:x<0,lambda x:x==0,lambda x:x>0))
    rows.append([names[a],g['joint_arrivals'],wins,fmt(sum(diffs)/60 if diffs else None,1),
                 fmt(s['roll_rms_deg']-r['roll_rms_deg'],3),s['proposed'],s['interventions']])
table(348,['Model','Joint WP','F / T / S','Δ min','Δ RMS, °','Scored','Accepted'],
      [155,111,113,88,103,103,100],rows,22,(1,),9.8)
para(38,432,'F / T / S counts faster, tied and slower paired arrivals. Deltas subtract the same model without advice. A negative time delta means earlier arrival. Scored counts eligible decisions that reached the two-heading predictor.',size=9.7,leading=13,col=muted)
note(465,'One case accounts for the time advantage over physical NMPC',
     'With higher drag on 12 December, SAIL-JEPA with paired advice saved 6,915 s against physical NMPC. Across the four other joint arrivals it took 250 s longer in total. The paired head itself saved only 65 s over SAIL-JEPA without advice. Both learned families used the same slow context and projection.',74)
cv.showPage()
head(3,'Offshore Final Star   /   first leg','Where the tactical advice changed the track',
     'Each panel shows progress along the same 4.51 km leg from left to right. Vertical distance is signed cross-track deviation. The two axes have different scales to show each turn.')
curves={}
for d in design['dates']:
    for s in design['scenarios']:
        for a in ('physical','jepa','jepa_pair'):
            with np.load(D/'navigation'/d/s/a/'trace.npz',allow_pickle=False) as z:
                xy=z['states'][:,:2]
                curves[d,s,a]=(xy@bearing,xy@normal,np.flatnonzero(z['tactical_active']))
scale=max(350.,100*np.ceil(max(np.max(abs(v[1])) for v in curves.values())/100))
low=min(-100.,100*np.floor(min(np.min(v[0]) for v in curves.values())/100))
high=max(4600.,100*np.ceil(max(np.max(v[0]) for v in curves.values())/100))
palette={'physical':'#6A8391','jepa':copper,'jepa_pair':teal}
for x,a in zip((38,200,363),palette):
    rule(x,143,x+20,143,palette[a],1.7)
    txt(x+25,146,names[a],9.5,'B',palette[a])
def marker(x,y,color,r=2.3):
    cv.setFillColor(HexColor(color));cv.circle(x,H-y,r,fill=1,stroke=0)
marker(620,143,navy)
txt(629,146,'Accepted tactical change',9.5,'B',navy)
for j,s in enumerate(design['scenarios']):
    x=99+245*j
    txt(x+112,171,('Nominal','Weaker, rotated wind','Higher drag')[j],10.7,'B',navy,'c')
    for i,d in enumerate(design['dates']):
        y=184+100*i
        w,h=230.,84.
        area(x,y,w,h,fog,3)
        xx=lambda q:x+w*(q-low)/(high-low)
        yy=lambda q:y+h*.5-h*.5*q/scale
        rule(x,yy(0),x+w,yy(0),line,.8)
        for q in (0,np.linalg.norm(goal)):rule(xx(q),y,xx(q),y+h,line,.85)
        if not j:txt(38,y+45,str(int(d[-2:]))+' Dec',10,'B',navy)
        for a,c in palette.items():
            along,cross,idx=curves[d,s,a]
            p=cv.beginPath()
            p.moveTo(xx(along[0]),H-yy(cross[0]))
            for k in range(1,len(along)):
                p.lineTo(xx(along[k]),H-yy(cross[k]))
            cv.setStrokeColor(HexColor(c));cv.setLineWidth(1.05);cv.drawPath(p,stroke=1,fill=0)
            for k in idx:marker(xx(along[k]),yy(cross[k]),navy,2.1)
        if i==2:
            txt(xx(0),y+98,'0',8.5,'R',muted)
            txt(xx(np.linalg.norm(goal)),y+98,'4.51 km',8.5,'R',muted,'r')
para(38,509,f'Each panel spans ±{scale:,.0f} m across the leg. Vertical rules mark departure and waypoint progress. The nominal 250 m half-width guides tack selection and does not bound actual drift. With higher drag on 12 December, peak cross-track deviation reached 4,299 m for physical NMPC, 889 m for SAIL-JEPA and 873 m with paired advice.',size=9.6,leading=13,col=muted)
cv.showPage()
cv.save()
