"""Generate the English vector comparison from the current verified tables. Requires reportlab."""
import csv, json, os, sys
from pathlib import Path
from collections import Counter
from datetime import datetime
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4,landscape

D=Path(sys.argv[1]) if len(sys.argv)>1 else Path('runs/sail-peer-all17-20261215')
def load(n):return json.loads((D/n).read_text())
def rows(n):
    with (D/n).open() as f:return list(csv.DictReader(f))
R,P=load('report.json'),load('plan.json')
included=R.get('included_routes',list(P['routes']))
route_count=len(included)
target_count=sum(P['routes'][route]['targets'] for route in included)
until=datetime.fromisoformat(P['archive_end_utc'].rstrip('Z'))
has_followup='reruns' in R
pages=6 if has_followup else 5
F=('physical','jepa','supervised')
models=['Physical NMPC','SAIL-JEPA refit','Supervised refit']
route_names={'opencpn_001_003_test':'OpenCPN 001-003','opencpn_001_004_test':'OpenCPN 001-004',
'rotta_corfu_nord':'Corfu North','costiera':'Costiera','Taranto':'Taranto','offshore_train_spokes':'Offshore Training Star',
'offshore_validation_spokes':'Offshore Validation Star','offshore_final_spokes':'Offshore Final Star',
'naples_survey_12':'Naples Survey','naples_8_8nm_round_trip':'Naples Round Trip','naples_v2_return':'Naples Return',
'otranto_survey_12':'Otranto Survey','otranto_v2_return':'Otranto Return','otranto_short_test_loop':'Otranto Short Loop',
'otranto_001_002_test':'Otranto 001-002','otranto_short_001_003_loop':'Otranto 001-003 Loop','small route':'Small Route'}
def title(r):return route_names[Path(r).stem]
def num(v,dec=2,div=1):
    return '-' if v in ('',None) else f'{float(v)/div:,.{dec}f}'
for face,f in [('Sans','DejaVuSans'),('Bold','DejaVuSans-Bold'),('Serif','DejaVuSerif')]:
    pdfmetrics.registerFont(TTFont(face,'/usr/share/fonts/truetype/dejavu/'+f+'.ttf'))
W,H=landscape(A4)
output=D/f'SAIL-JEPA-{route_count}-routes.pdf'
temp=output.with_suffix('.tmp.'+str(os.getpid()))
c=Canvas(str(temp),pagesize=(W,H),pageCompression=1)
c.setTitle(f'SAIL-JEPA | Closed-loop navigation on {route_count} routes')
c.setAuthor('SAIL-JEPA simulation study')
ink='#102E43';muted='#465F70';line='#C7D6DD';soft='#F1F6F7';tint='#DEF0EE';teal='#00695F';orange='#92421F';white='#FFFFFF'
colors=['#354F66','#006A5E','#894320']
def text(x,y,s,size=9,col=ink,face='Sans',align='l',w=None):
    s=str(s)
    if w is not None:size=min(size,size*w/max(1,pdfmetrics.stringWidth(s,face,size)))
    c.setFont(face,size);c.setFillColor(HexColor(col))
    {'l':c.drawString,'r':c.drawRightString,'c':c.drawCentredString}[align](x,H-y,s)
def band(x,y,w,h,clr):
    c.setFillColor(HexColor(clr));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def rule(y,x=32,end=W-32):band(x,y,end-x,.65,line)
def head(i,section,name,sub):
    text(32,26,f'SAIL-JEPA    /    {route_count} ROUTES    /    '+section.upper(),9,teal,'Bold')
    status='FINAL AUDIT' if R['complete'] else 'IN PROGRESS'
    n=R['verified_episodes'];m=R['expected_episodes']
    text(W-32,26,f'{status}     {n:,} / {m:,} VERIFIED',9,teal if R['complete'] else orange,'Bold','r')
    band(32,35,W-64,2,line);band(32,35,(W-64)*n/m,2,teal)
    text(32,69,name,23,ink,'Serif')
    text(32,88,sub,9.3,muted,w=W-64)
    rule(558)
    text(32,576,'FOSSEN  6-DOF     /     WEATHER THROUGH '+until.strftime('%d %b %Y').upper(),8,ink,'Bold')
    text(W/2,576,'Audited '+R['updated_utc'][:16].replace('T',' ')+' UTC',8,muted,align='c')
    text(W-32,576,f'{i:02}   /   {pages:02}',8,teal,'Bold','r')
def panel(cohort):
    # A panel is never assembled from different seed counts on different routes.
    b=R['cohorts'][cohort]
    return 'all_seeds' if b['all_seeds']['paired_cases']==b['all_seeds']['planned_cases'] or cohort=='held_dates' else 'seed42'
def namepanel(p):return '3 seeds per network' if p=='all_seeds' else 'seed 42 only'
head(1,'Controller comparison','Waypoint completion, passage time and heel',
     'Matched route, launch time, archived weather, guidance and solver. The two refitted networks use forecast means. Heel trim and AIS are off.')
ys=[110,213,316,419]
for i,(cohort,p) in enumerate([('full_window','seed42'),('full_window','all_seeds'),('held_dates','seed42'),('held_dates','all_seeds')]):
    b=R['cohorts'][cohort][p];y=ys[i]
    label='19 Nov   /   nominal' if cohort=='full_window' else 'Held dates   /   three conditions'
    text(32,y,label+'   ·   '+namepanel(p),10.4,ink,'Bold')
    text(W-32,y,f"{b['paired_cases']} / {b['planned_cases']} matched      {b['joint_completions']} joint arrivals      {b['native_common_s']/3600:,.2f} h shared",8.6,muted,align='r')
    band(32,y+7,W-64,17,ink)
    x=[37,222,308,398,485,563,635,714,801]
    def trow(yy,fields,hd=False,model=0):
        for j,(xx,field) in enumerate(zip(x,fields)):
            text(xx,yy,field,7.8 if hd else 8.6,white if hd else (colors[model] if j==0 else ink),
                 'Bold' if hd or j==0 else 'Sans','l' if j==0 else 'r',115 if j==0 else x[j]-x[j-1]-7)
    trow(y+19,['Controller','Completed','Archive end','Waypoints','Time (h)','RMS (°)','Peak (°)','>10° (min)','5 s peak (°)'],True)
    if b['paired_cases']:
        for k,m in enumerate(F):
            z=b['models'][m];top=y+24+k*17
            band(32,top,W-64,17,soft if k%2==0 else white)
            trow(top+12,[models[k],f"{z['completed']}/{z['runs']}",z['archive_censored'],
                         f"{z['reached_waypoints']}/{z['target_waypoints']}",num(z['pooled_time_s'],3,3600),
                         num(z['native_rms_roll_deg'],3),num(z['native_peak_roll_deg']),num(z['native_above_10_s'],2,60),
                         num(z['peak_abs_roll_deg'])],False,k)
    else:
        band(32,y+24,W-64,51,soft)
        text(42,y+54,'Awaiting a complete, verified group of runs.',9,muted)
    rule(y+75)
text(32,513,'Reading the comparison',10,teal,'Bold')
text(32,528,'Each scenario has one physical run and one or three runs per network. The seed 42 panel is a subset. Passage time sums scenario means on joint arrivals only.',8.6,muted,w=W-64)
text(32,542,'Roll uses the shortest shared window and 0.05 s samples. The last column shows what 5 s logging captured. Peaks span all seeds in each panel.',8.6,muted,w=W-64)
c.showPage()
routes=rows('routes.csv')
cov=rows('coverage.csv')
for i,cohort in enumerate(('full_window','held_dates'),2):
    p=panel(cohort)
    b=R['cohorts'][cohort][p]
    head(i,'Route comparison',('Nominal departure on 19 November' if i==2 else 'Three held-out weather dates'),
        ('Full route-specific time limits. The departure date overlaps training.' if i==2 else 'Departures on 26 November, 1 December and 6 December. Nominal, weak-wind and added-damping cases.')+
        '    |    '+namepanel(p)+'    |    All dates in 2026 UTC.')
    data={(r['route'],r['family']):r for r in routes if r['panel']==p and r['cohort']==cohort}
    text(32,113,'Route',9.4,ink,'Bold')
    text(184,113,'Cases',8.4,muted,'Bold','r')
    origins=[194,365,539,683];ends=[361,535,679,810]
    for j,k in enumerate(['Waypoints reached','Mean time (h)','RMS roll (°)','Peak roll (°)']):
        center=(origins[j]+ends[j])/2
        text(center,113,k,9.1,ink,'Bold','c')
        band(origins[j],120,ends[j]-origins[j],18,soft)
        for z,ab in enumerate(['NMPC','JEPA','Sup.']):
            text(origins[j]+(z+.5)*(ends[j]-origins[j])/3,132,ab,8.1,colors[z],'Bold','c')
    text(32,131,'Verified scenarios',8.2,muted)
    for k,r in enumerate(sorted(included,key=title)):
        y=138+20.4*k
        row=[data[(r,m)] for m in F]
        pairs=int(row[0]['paired_cases'])
        if k%2==0:band(32,y,W-64,20.4,soft)
        text(35,y+13.8,title(r),8.65,ink if pairs else muted,'Bold' if pairs else 'Sans',w=115)
        text(184,y+13.8,str(pairs)+'/'+row[0]['planned_cases'],8.5,teal if pairs else muted,'Bold','r')
        if not pairs:
            a=[v for v in cov if v['route']==r and v['cohort']==cohort and
               (p=='all_seeds' or v['arm']=='zero' or v['arm'].endswith('42'))]
            n=sum(v['status']=='verified' for v in a)
            active=sum(v['status']=='partial' for v in a)
            mess=(f'{n} / {len(a)} runs verified' if n or active else 'Queued')+(f'     {active} in progress' if active else '')
            text(201,y+13.8,mess,8.3,muted)
            continue
        for z,q in enumerate(row):
            fields=[q['reached_waypoints']+'/'+q['target_waypoints'],num(q['equal_route_time_s'],3,3600),
                    num(q['native_rms_roll_deg'],3),num(q['native_peak_roll_deg'])]
            for j,value in enumerate(fields):
                text(origins[j]+(z+.5)*(ends[j]-origins[j])/3,y+13.8,value,8.35,colors[z],'Sans','c',w=(ends[j]-origins[j])/3-2)
    if route_count==16:
        text(32,478,'Corfu North was excluded after the study began. Its original results remain in the 17-route audit.',8.8,orange,'Bold')
    rule(485)
    text(32,504,'Physical NMPC  /  SAIL-JEPA refit  /  supervised refit',9.6,teal,'Bold')
    text(32,520,'Cases count fully audited scenarios, including stops. Waypoint totals include each network seed. Mean time excludes any scenario where a member stopped early.',8.6,muted,w=W-64)
    text(32,535,'A dash denotes unavailable values. Roll metrics include incomplete runs on the common time window. Peak is the largest absolute angle over the indicated seeds.',8.6,muted,w=W-64)
    c.showPage()
head(4,'Coverage and exclusions','Weather coverage and mission endpoints',
     'Time limits use the lesser of the route budget and the remaining archive. The final weather field is at '+until.strftime('%H:%M UTC on %d %B %Y')+'.')
xs=[38,210,302,408,509,607,702,801]
band(32,108,W-64,22,ink)
for j,s in enumerate(['Launch UTC','Condition','Archive left','Verified','Finished','Archive end','Time cap','Other stop']):
    text(xs[j],122,s,8.3,white,'Bold','l' if j==0 else 'r')
for j,(day,v) in enumerate(dict.fromkeys((c['day'],c['variant']) for c in P['cases'])):
    a=[r for r in cov if r['day']==day and r['variant']==v]
    counts=Counter(r['terminal'] for r in a if r['status']=='verified')
    y=130+j*22
    if j%2==0:band(32,y,W-64,22,soft)
    nv=sum(counts.values())
    fields=[day,{'nominal':'Nominal','weather_minus':'Weak wind','hydrodynamics':'Added damping'}[v],
           str(int((until-datetime.fromisoformat(day)).total_seconds()//3600))+' h',f'{nv}/{len(a)}',counts['completed'],counts['archive_censored'],
           counts['route_time_cap'],nv-sum(counts[k] for k in ('completed','archive_censored','route_time_cap'))]
    for k,s in enumerate(fields):
        text(xs[k],y+14.5,s,8.9,teal if k==3 and nv else ink,'Bold' if k in (0,3) else 'Sans','l' if k==0 else 'r')
rule(350)
for j,(titleline,note) in enumerate([
    ('Mission design',f'{route_count} frozen GPX routes, {target_count} ordered targets and a 40 m arrival radius. The two networks use seeds 42, 43 and 44. The physical run is shared across seeds.'),
    ('Control and forcing','Each comparison uses the same archived fields, Fossen plant variant and guide. IPOPT starts from the best feasible grid point. A verified fallback is available.'),
    ('Weather stress tests','Weak wind scales local speed by 0.8 and rotates direction by -15°. Added damping increases surge and sway quadratic resistance by 20% and 15%.'),
    ('Censoring and audit','An archive stop records an unfinished mission at the weather boundary. A time cap means the full budget expired. All other terminal causes remain in episodes.csv.')
]):
    y=376+j*43
    text(32,y,titleline,10.2,teal,'Bold')
    text(32,y+15,note,8.8,muted,w=W-64)
text(32,544,f"{len(R['audit_errors'])} audit issues. The companion waypoint ledger records arrivals and unreached targets separately for every verified run.",8.6,ink,'Bold')
c.showPage()
head(5,'Held-out weather','Performance by departure and condition',
     'Each row includes only routes with all seven runs verified. Time uses joint arrivals. Roll uses the common interval of every matched route.')
band(32,104,W-64,21,ink)
cols=[37,158,285,359,418,494,567,629,696,748,803]
for j,label in enumerate(['Departure  /  condition','Controller','Matched','Joint','Finished','Archive end','Waypoints','Mean h','RMS (°)','Peak (°)','>10° min']):
    text(cols[j],118,label,8.0,white,'Bold','l' if j<2 else 'r')
held=[r for r in R['launch_conditions'] if r['day']!=P['days'][0]]
assert len(held)==9
for i,s in enumerate(held):
    y=125+i*42.5
    if i%2==0:band(32,y,W-64,42.5,soft)
    day={'2026-11-26':'26 November','2026-12-01':'1 December','2026-12-06':'6 December'}[s['day']]
    case={'nominal':'Nominal','weather_minus':'Weak wind','hydrodynamics':'Added damping'}[s['variant']]
    text(37,y+17,day,8.6,ink,'Bold')
    text(37,y+30,case,8.6,muted)
    text(cols[2],y+24,f"{s['paired_cases']}/{route_count}",8.6,ink,'Bold','r')
    text(cols[3],y+24,s['joint_completions'],8.6,ink,'Bold','r')
    if not s['paired_cases']:
        text(397,y+24,'Awaiting a fully matched route.',8.5,muted)
        continue
    for k,m in enumerate(F):
        x=s['models'][m]
        yy=y+10.5+k*13.4
        text(cols[1],yy,['NMPC','SAIL-JEPA','Supervised'][k],8.3,colors[k],'Bold')
        vals=[f"{x['completed']}/{x['runs']}",x['archive_censored'],f"{x['reached_waypoints']}/{x['target_waypoints']}",
              num(x['equal_route_time_s'],3,3600),num(x['native_rms_roll_deg'],3),num(x['native_peak_roll_deg']),num(x['native_above_10_s'],1,60)]
        for j,value in enumerate(vals,4):
            text(cols[j],yy,value,8.3,ink,'Sans','r',w=cols[j]-cols[j-1]-4)
    rule(y+42.5)
text(32,522,'Matched counts include stops. Joint counts require all seven arrivals. Archive end counts weather-limited stops only.',8.7,muted,w=W-64)
text(32,538,'Time and exposure average the three network seeds per route. Exposure sums minutes above 10° across shared windows. Peaks are maxima across seeds.',8.7,muted,w=W-64)
c.showPage()
if has_followup:
    rr=R['reruns']
    first=load('baseline-16/report.json')
    proof=load('prefix_audit.json')
    assert len(proof)==rr['runs'] and all(z['prefix_exact'] for z in proof)
    head(6,'Weather follow-up','What changed with longer weather coverage',
         f"Of {R['verified_episodes']:,} trials, {rr['runs']} previously ended at the weather boundary. The other {R['parent_retained']} outcomes were carried forward unchanged.")
    text(32,116,'Outcomes of the repeated missions',11,ink,'Bold')
    def line_table(y,titles,rows,xs):
        band(32,y,W-64,19,ink)
        for i,k in enumerate(titles):
            text(xs[i],y+13,k,8.1,white,'Bold','l' if i==0 else 'r',w=115 if i==0 else xs[i]-xs[i-1]-6)
        for j,row in enumerate(rows):
            top=y+19+j*20
            if j%2==0:band(32,top,W-64,20,soft)
            for i,k in enumerate(row):
                text(xs[i],top+13.5,k,8.8,colors[j] if not i and j<3 else ink,'Bold' if not i else 'Sans',
                     'l' if not i else 'r',w=118 if not i else xs[i]-xs[i-1]-5)
        rule(y+19+20*len(rows))
    line_table(128,['Controller','Repeated','Arrived','Archive end','Time cap','Other stop','WP before','WP after','WP added'],
               [[models[k],z['runs'],z['completed'],z['archive_censored'],z['route_time_cap'],z['other_stops'],
                 f"{z['before_waypoints']}/{z['target_waypoints']}",f"{z['after_waypoints']}/{z['target_waypoints']}",z['added_waypoints']]
                for k,m in enumerate(F) for z in [rr['models'][m]]],[38,229,296,386,457,533,628,717,801])
    text(32,226,'Each initial stop was at the end of the weather record. The selected subset cannot establish which controller performs best.',8.8,muted)
    text(32,258,'Matched comparison on the three held-out dates',11,ink,'Bold')
    old=first['cohorts']['held_dates']['all_seeds']
    new=R['cohorts']['held_dates']['all_seeds']
    text(32,277,f"Joint arrivals increased from {old['joint_completions']} to {new['joint_completions']} of {new['paired_cases']} cases. All rates below use all cases and every seed.",9,muted)
    def pct(a,b):return f'{100*a/b:.2f}%'
    line_table(289,['Controller','Finish before','Finish after','WP before','WP after','Δ WP (pp)','Roll RMS (°)','>10° share'],
        [[models[k],pct(u['completed'],u['runs']),pct(v['completed'],v['runs']),pct(u['reached_waypoints'],u['target_waypoints']),
          pct(v['reached_waypoints'],v['target_waypoints']),f"{100*(v['reached_waypoints']-u['reached_waypoints'])/v['target_waypoints']:+.2f}",
          num(v['native_rms_roll_deg'],3),pct(v['native_above_10_s'],new['native_common_s'])]
         for k,m in enumerate(F) for u,v in [(old['models'][m],new['models'][m])]],
         [38,244,337,427,514,602,705,801])
    text(32,388,'WP denotes ordered waypoint arrivals. Roll RMS and exposure use the extended common windows at 0.05 s resolution.',8.8,muted)
    text(32,418,'Integrity of the repeated trajectories',11,ink,'Bold')
    for j,s in enumerate([
        f"All {len(proof)} repeats reproduced the original state and command histories through the previous cutoff, covering {sum(p['prefix_decisions'] for p in proof):,} decisions.",
        "The 6 December launch now has 311 h of weather. Both earlier held-out dates have full coverage of their route-specific budgets.",
        "Transit times are compared only within the same set of joint arrivals. Total passage hours across different arrival sets cannot be compared directly.",
        "The simulator used model fields valid at each navigation time. Some fields were forecasts when retrieved on 18 December.",
        "Corfu North was excluded after the experiment began. No failed controls or mission timeouts were rerun as part of this extension."]):
        text(32,440+20*j,s,9,muted,w=W-64)
    c.showPage()
c.save()
temp.replace(output)
