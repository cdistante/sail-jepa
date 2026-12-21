"""Direct generation comparison for the archived matched navigation trials. Requires ReportLab."""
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
file=D/'SAIL-JEPA-v1-vs-v2.pdf'
file.parent.mkdir(exist_ok=True,parents=True)
cv=Canvas(str(file),pagesize=(W,H))
cv.setAuthor('SAIL-JEPA research project')
cv.setTitle('SAIL-JEPA | Direct generation comparison')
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
    txt(823,573,f'{n:02d}    /    02',9,'B',teal,'r')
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
import csv
with (D/'paired.csv').open() as f:
    data=list(csv.DictReader(f))
a=read('audit.json')
assert a['verified'] and a['new_runs']==27 and len(data)==27
s=a['summary']
names={'physical':'Physical NMPC','supervised':'Supervised','v1':'SAIL-JEPA v1','v2':'SAIL-JEPA v2'}
head(1,'Matched controls   /   27 conditions','Is the new controller better?',
     'Twenty-seven new v1 simulations use the same phase-blind forecast, control clock, chart checks and solver as the recorded v2 trials. All networks use seed 42. Each test covers three dates and three conditions.')
sub(146,'Arrival, progress and roll on matched observations')
table_rows=[]
for k,arm in names.items():
    small,hour,leg=[s[t]['models'][k] for t in ('small','hour','leg')]
    table_rows.append([arm, f"{small['waypoints']}/{small['targets']}",fmt(small['time_s'],0),
            fmt(small['roll_rms_deg'],3),fmt(hour['mean_progress_m'],1),
            f"{leg['waypoints']}/{leg['targets']}",fmt(leg['time_s'],0),fmt(leg['roll_rms_deg'],3)])
table(162,['Controller','Small WP','Time, s','RMS, °','1 h gain, m','Leg WP','Time, s','RMS, °'],
      [172,85,87,80,100,81,94,83],table_rows,23,(3,))
para(38,296,'Small Route has two ordered waypoints. The one-hour gain measures how much closer the boat gets to the first offshore target. A separate six-hour test runs to that target. Times sum only joint arrivals. Roll RMS uses the shortest common interval within each condition.',size=9.8,leading=13,col=muted)
sub(348,'Change from v1 to v2')
for x,k,desc in [(38,'small','Small Route'),(305,'hour','First hour offshore'),(570,'leg','First offshore leg')]:
    m=s[k]['models']
    v1,v2=m['v1'],m['v2']
    if k=='hour':
        val=v2['mean_progress_m']-v1['mean_progress_m']
        label=f'{val:+.1f} m'
        text='Mean change in progress'
        subline='Nine first-hour windows'
        favorable=val>0
    else:
        delta=v2['time_s']-v1['time_s']
        label=f'{delta:+,.0f} s'
        text='Total change in arrival time'
        c=s[k]['contrast']
        subline=f"{c['faster']} faster, {c['tied']} tied, {c['slower']} slower"
        favorable=delta<0
    txt(x,375,desc,11,'B',ink)
    txt(x,404,label,21,'B',teal if favorable else copper)
    txt(x,425,text,10,'R',ink);txt(x,443,subline,9.5,'R',muted)
note(462,'The comparison changes the controller package, including training and projection',
     'The v1 arm uses the original peer-study weights and cost in the v2 simulator harness. V2 uses the residual model, IMU and slow adaptation. Its two-heading comparison runs only on the first-leg test. All configurations disable physical flap trim and AIS. The separate harmonic forecast does not drive the boat.',78)
cv.showPage()
head(2,'Paired results   /   where the gains occur','Which conditions account for the difference?',
    'Small Route and the one-hour windows start at midnight UTC. The first-leg tests start at 02:30 UTC on later dates. Negative time differences and positive progress differences favor v2.')
parts={k:[r for r in data if r['suite']==k] for k in ('small','hour','leg')}
def day(x):return str(int(x[8:]))+(' Nov' if x[5:7]=='11' else ' Dec')
def result(r,arm):
    if r[arm+'_status']=='completed':return fmt(float(r[arm+'_elapsed_s']),0)+' s'
    return fmt(float(r[arm+'_final_distance_m']),0)+' m left'
rows=[]
for small,hour,leg in zip(parts['small'],parts['hour'],parts['leg'],strict=True):
    assert small['day']==hour['day'] and small['scenario']==hour['scenario']==leg['scenario']
    label={'nominal':'Nominal','weather_minus':'Weaker wind','hydrodynamics':'Higher drag'}[leg['scenario']]
    dt=float(leg['v2_minus_v1_time_s']) if leg['joint']=='True' else None
    rows.append([day(small['day']),label,f"{float(small['v2_minus_v1_time_s']):+.0f}",
                 f"{float(hour['v2_minus_v1_progress_m']):+.1f}",day(leg['day']),result(leg,'v1'),result(leg,'v2'),
                 f'{dt:+,.0f}' if dt is not None else '—'])
table(143,['Early date','Condition','Small Δs','Hour Δm','Leg date','Leg v1','Leg v2','Leg Δs'],
    [90,116,85,84,86,111,113,84],rows,23,(),9.7)
para(38,393,'Leg entries show arrival times in seconds or remaining distance in metres when the six-hour limit expires. A near miss outside the 40 m radius is still a missed waypoint. All three scenarios on a date share a weather archive.',size=9.8,leading=13,col=muted)
c=s['leg']['contrast']
peak=min((r for r in parts['leg'] if r['joint']=='True'),key=lambda r:float(r['v2_minus_v1_time_s']))
dt=float(peak['v2_minus_v1_time_s'])
ident={'nominal':'nominal conditions','weather_minus':'weaker wind','hydrodynamics':'higher drag'}[peak['scenario']]
other=c['time_delta_s']-dt
note(439,'Sensitivity to a single first-leg result',
     f"The most favorable v2 time difference was {dt:+,.0f} s on {day(peak['day'])} under {ident}. The other joint arrivals sum to {other:+,.0f} s. In the first-hour test the mean advantage comes from 1 December. All three windows on 6 December favor v1.",65)
para(38,526,'Simulation only. Each archive sample had a valid time at or before the decision. Marine bulletin issue and receipt times are unknown. This comparison does not establish a general advantage across the 16-route suite.',size=9.5,leading=12,col=muted)
cv.showPage();cv.save()
