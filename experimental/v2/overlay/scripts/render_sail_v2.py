"""Vector report for the reviewed, frozen 2026 v2 pilot. Requires ReportLab."""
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
file=D/('SAIL-JEPA-v2.pdf' if (D/'comparison.json').exists() else 'checks/preview.pdf')
file.parent.mkdir(exist_ok=True,parents=True)
cv=Canvas(str(file),pagesize=(W,H))
cv.setAuthor('SAIL-JEPA research project')
cv.setTitle('SAIL-JEPA v2 | Causal residual control and paired simulation tests')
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
    txt(823,573,f'{n:02d}    /    07',9,'B',teal,'r')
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
def boxed(x,y,w,title,rows,bg=fog,col=navy):
    area(x,y,w,70,bg,5)
    txt(x+11,y+20,title,11,'B',col,limit=w-22)
    for k,row in enumerate(rows):txt(x+11,y+39+k*14,row,9.2,'R',col,limit=w-22)

head(1,'Architecture and study design','What SAIL-JEPA v2 adds to NMPC',
     'A learned residual corrects a calibrated forecast. The optimizer still chooses the rudder and flap, subject to physical and chart checks.')
boxed(38,130,170,'Causal measurements',['75 s history at 0.2 Hz','15 s IMU buffer at 10 Hz'])
boxed(231,130,170,'Multimodal encoder',['Weather and depth grids','64 latent channels'],sea,teal)
boxed(424,130,195,'Action-conditioned prior',['FiLM dynamics and state probe','4 stages of 5 s per command'],sea,teal)
boxed(642,130,181,'Command ranking',['Physical cost difference','plus a learned critic'],sea,teal)
for x in (208,401,619):arrow(x+2,165,x+21)
boxed(38,225,170,'Calibrated Fossen',['No true phase or heave','Nine candidate commands'])
boxed(231,225,170,'Tactical advice',['5, 10 or 15 min forecast','Shared guide can veto'],sea,teal)
boxed(424,225,195,'Grid-first NMPC',['PSD correction, L1 ≤ 0.12','IPOPT, up to 20 iterations'],navy,white)
boxed(642,225,181,'Simulated vessel',['Apply rudder and flap','Check depth at 20 Hz'],navy,white)
arrow(403,260,422);arrow(621,260,640)
rule(316,200,316,225,muted);rule(313,221,316,225,muted);rule(319,221,316,225,muted)
rule(120,225,120,210,sky);rule(120,210,470,210,sky);rule(470,210,470,200,sky)
rule(467,204,470,200,sky);rule(473,204,470,200,sky)
# Route the learned cost to the solver, never directly to the actuator.

rule(730,200,730,215,teal,1.25);rule(730,215,555,215,teal,1.25);rule(555,215,555,225,teal,1.25)
rule(552,221,555,225,teal);rule(558,221,555,225,teal)
rule(730,295,730,311,muted);rule(730,311,26,311,muted);rule(26,311,26,165,muted);arrow(26,165,38)
txt(430,331,'Executed actions and observed motion feed the next decision and the delayed 20 s update.',10,'B',muted,'c')
sub(366,'How the evidence is separated')
for x,a,b,t in [(38,'1,200','training groups','5 routes × 12 dates × 20 histories'),
                (305,'180','validation groups','Offshore Validation Star, 3 dates'),
                (571,'180','test groups','Offshore Final Star, 3 dates')]:
    txt(x,400,a,23,'B',teal);txt(x,420,b,11,'B',ink);txt(x,438,t,9.2,'R',muted)
note(462,'What was withheld',
     'Each group contains nine candidates from one initial state. All 408 previous ranking states were excluded by exact fingerprint. The nearest train and test observations were 20.8 km apart. The archive establishes valid times, but actual bulletin delivery times are unknown.',77)
cv.showPage()
if not (D/'evaluation/metrics.json').exists():
    cv.save();sys.exit()
E=read('evaluation/metrics.json')
F=read('forward/evaluation/metrics.json')
A=read('evaluation/opportunities.json')
extra=read('evaluation/projection_test.json')['per_seed']
def scores(report=E):
    return {r['method']:r for r in report['summary'] if r['condition']=='all'}
def project(name,method,key):
    return mean(r[key] for r in extra if r['condition']=='all' and r['method']==method and r['projection']==name)
def conf(kind,key):
    v=A['paired'][kind][key]
    return f"{v['delta']:+.3f} [{v['conditional_95'][0]:+.3f}, {v['conditional_95'][1]:+.3f}]"
names=dict(physical='Calibrated Fossen',supervised='Supervised',jepa='SAIL-JEPA v2',no_imu='Without IMU',no_ranking='Without ranking bundle',
           absolute='Absolute-state probe',no_film='Without FiLM',persistence='Constant velocity')
main=('physical','supervised','jepa')
overall=scores()
head(2,'Offshore Final Star   /   held-out predictions','Both learned models improve position forecasts',
     'The three methods use identical input histories and commands. The physical baseline never sees the true wave phase. Learned metrics average three paired initializations.')
sub(143,'Forecast error at 20 s')
cols=['Model','Position, m','Heave, m','Roll, °','Pitch, °','Action Δ, m','Coverage','Width, m']
def error_row(r):
    return [names[r['method']],*[fmt(r[k],3) for k in ('position_m','heave_m','roll_deg','pitch_deg','difference_position_m')],
            'n/a' if r['heave_coverage95_pct'] is None else fmt(r['heave_coverage95_pct'],1)+'%',fmt(r['heave_width95_m'],3)]
table(157,cols,[174,90,81,73,71,91,83,81],[error_row(overall[m]) for m in main],24,(2,))
para(38,270,'All errors are RMSE. Action Δ measures the position difference between commands. Giving every action the same forecast yields 4.528 m. The final two columns show empirical coverage and mean width of nominal 95% heave intervals.',size=9.6,leading=13,col=muted)
sub(320,'What changes when components are removed?')
one={r['method']:r for r in E['per_seed'] if r['condition']=='all' and r['seed']==42}
table(332,cols,[174,90,81,73,71,91,83,81],[error_row(one[m]) for m in ('jepa','no_imu','no_film','no_ranking','absolute')],20,(0,),9.4)
note(465,'The advantage over the supervised model is uncertain',
    'The mean position difference in metres is '+conf('supervised','position_m')+' against supervised training and '+conf('physical','position_m')+' against Fossen. Brackets give conditional 95% intervals from 2,000 paired resamples of initial states within date and scenario. Ablations use only seed 42.',76)
cv.showPage()

head(3,'Decision quality   /   nine commands per state','The bounded cost changes few grid winners',
     'Agreement compares the ordering of two commands with the realized Fossen cost. Regret is the extra realized cost of the selected command relative to the best of nine. Lower regret is better.')
sub(143,'From model output to screened grid ranking')
rows=[]
for variant,method,label in [('physical','physical','Physical cost'),('raw','supervised','Supervised, raw'),('raw','jepa','SAIL-JEPA, raw'),
        ('elementwise','supervised','Supervised, primary'),('elementwise','jepa','SAIL-JEPA, primary'),
        ('shared_gain','supervised','Supervised, shared gain'),('shared_gain','jepa','SAIL-JEPA, shared gain')]:
    raw=variant in ('raw','physical')
    def get(key):
        if raw:return overall[method]['raw_'+key]
        return project(variant,method,'active_pct' if key=='active_pct' else 'bounded_'+key)
    rows.append([label,fmt(get('concordance_pct')),fmt(get('near_pct')),fmt(get('regret'),4),fmt(get('top_pct'),1),
                 fmt(get('changed_pct'),1),'n/a' if raw else fmt(get('active_pct'),1)])
table(156,['Grid score','Agree, %','Near, %','Regret','Top 1, %','Changed, %','Fit active, %'],[201,87,86,86,86,100,100],rows,21,(4,6),9.6)
para(38,342,'Near means a nominal gap below 0.24 (2,366 pairs). Changed counts a different grid winner from the physical baseline. Shared gain scales all nine scores together. It was added after observing frequent fit rejections, so its evidence is exploratory.',size=9.6,leading=13,col=muted)
op=A['opportunities']
sub(393,'How much can an allowed correction change?')
fixed,wrong=op['immutable_pairs'],op['immutable_physical_inversions']
for x,value,caption,color in [(38,f"{fixed:,} / 6,480",'pair orders cannot change',navy),
    (306,f"{wrong:,} / 1,047",'physical inversions remain',copper),
    (573,fmt(op['optimistic_ceiling_pct'])+'%','optimistic agreement ceiling',teal)]:
    txt(x,425,value,21,'B',color);txt(x,445,caption,10,'R',muted)
note(465,'Why 96% is out of reach on this grid',
    'With L1 coefficient norm at most 0.12, a pairwise cost gap can change by at most 0.12 times the largest absolute difference of its quadratic basis features. Even correcting every other error leaves 649 inversions. This bound applies to these grid pairs only. It does not bound continuous IPOPT decisions or voyage outcomes.',76)
cv.showPage()
phase=read('evaluation/phase_probe.json')['results']
wave=read('wave-readout/results.json')['summary']
vmap={(r['arm'],r['mode'],r['condition']):r for r in wave if r['seconds']==20}
head(4,'Additional experiment   /   7–18 December 2026','A direct IMU path improves the motion forecast',
     'The isolated sensor branch retains more linearly decodable wave information than the fused state. A second readout sends the recent acceleration signal directly to the residual forecast.')
sub(142,'Current phase error on the original 180 test histories')
for i,(k,label) in enumerate([('no_imu','Latent without IMU'),('jepa','Fused SAIL-JEPA'),('supervised','Fused supervised'),('imu_cnn','IMU encoder only'),('raw_imu','Raw IMU history')]):
    x=39
    y=164+i*19
    v=phase[k]['test']['wrapped_mae_deg']
    color=teal if k in ('raw_imu','imu_cnn') else sky if k=='jepa' else muted
    txt(x,y,label,9,'R',ink);area(160,y-9,206,9,fog);area(160,y-9,v/100*206,9,color)
    txt(412,y,fmt(v)+'°',9.4,'B',color,'r')
para(442,165,'A separate linear decoder estimates the current phase from each representation. It uses simulated phase labels only for this diagnostic. A uniform random guess has 90° expected error. Each representation comes from a frozen seed-42 model or the raw window.',369,9.7,14)
para(442,233,'Low linear decodability can also reflect a nonlinear encoding. It does not show that the underlying information was destroyed.',369,9.3,13,muted)
sub(282,'A new 20 s test on 360 histories and 3,240 branched commands')
rows=[]
for k in main:
    for mode in ('frozen','direct_imu'):
        r=vmap[k,mode,'all']
        rows.append([names[k],'Off' if mode=='frozen' else 'On',
                     *[fmt(r[key],3) for key in ('position_m','heave_m','roll_deg','pitch_deg')],
                     fmt(r['bounded_concordance_pct'],2)])
table(295,['Base forecast','Direct IMU','Position, m','Heave, m','Roll, °','Pitch, °','Agreement, %'],
      [188,91,110,92,81,82,132],rows,20.5,(5,),9.6)
para(38,455,'A harmonic fit uses trailing acceleration, GNSS fixes and the current wave field. The residual head uses training motion targets only. These later dates were excluded from all fits and checkpoint selection. The new head did not steer the navigation pilots.',size=9.4,leading=13,col=muted)
note(482,'What changes on new dates',
     'SAIL-JEPA reduces heave RMSE by 41.9%, pitch by 27.5% and roll by 13.3% against its own frozen forecast. With the same direct path, it beats supervised heave RMSE on all 12 days. Supervised training retains lower pooled position and roll errors.',61)
cv.showPage()

if not (D/'small_comparison.json').exists():
    cv.save();sys.exit()
full=(D/'comparison.json').exists()
results=read('comparison.json' if full else 'small_comparison.json')

labels={'physical':'Physical NMPC','supervised':'Supervised','jepa':'SAIL-JEPA','jepa_adaptive':'SAIL-JEPA + context','jepa_tactical':'SAIL-JEPA + context + tactics'}
def navtable(section):
    rows=[]
    for proj in ['pilot','scaled']:
        for method,label in labels.items():
            if proj=='scaled' and method=='physical':continue
            r=section['arms'][proj+'_'+method]
            outcome=(fmt(r['paired_finished_s'],0) if section is results['small'] else fmt(r['mean_progress_m'],1))
            rows.append([label,'Base' if method=='physical' else 'Primary' if proj=='pilot' else 'Shared',
                         f"{r['waypoints']}/{r['targets']}",outcome,fmt(r['roll_rms_deg'],3),
                         fmt(r['roll_peak_deg']),fmt(r['above10_s'],1),fmt(r['active_pct'],1)])
    col='Time, s' if section is results['small'] else 'Gain, m'
    table(135,['Controller','Projection','WP',col,'RMS, °','Peak, °','>10°, s','Fit, %'],
          [213,86,75,85,80,74,87,68],rows,20.8,(4,8),9.2)
def control_stat(x,y,value,label,color=teal):
    txt(x,y,value,19,'B',color,limit=235)
    txt(x,y+18,label,9.1,'R',muted,limit=240)
small=results['small']
head(5,'Small Route   /   closed-loop test','Small Route | Nine paired conditions',
     'Two ordered targets, three dates and three plant conditions. Each configuration uses the same controller settings and seed 42. A waypoint is reached within 40 m at a 5 s control endpoint.')
navtable(small)
para(38,360,f"Time sums the {small['matched_groups']} jointly completed cases. Roll uses the shortest common interval within each case, integrated at 20 Hz. Fit is the percentage of control cycles with a nonzero neural correction. Both projections reproduced the same physical traces.",size=9.6,leading=13,col=muted)
sm=small['arms']
sub(406,'What the adaptive controller actually did')
for x,method,descr in [(38,'pilot_jepa_tactical','primary'),(301,'scaled_jepa_tactical','shared gain')]:
    a=sm[method]
    control_stat(x,436,f"{a['updates']:,} / {a['rollbacks']:,}",f'updates / rollbacks, {descr}')
control_stat(566,436,str(sum(sm[p+'_jepa_tactical']['tactical_interventions'] for p in ('pilot','scaled'))),'tactical changes across the two fits',copper)
note(469,'How to read the comparison',
     'The context is updated only after choosing the current action. Unmatched four-command sequences are replayed from frozen issue-time inputs. These retrospective updates do not measure advance prediction accuracy. Physical flap trim and AIS are disabled for every controller.',72)
cv.showPage()
if not full:
    cv.save();sys.exit()
off=results['offshore']
head(6,'Offshore Final Star   /   one-hour windows','How much closer is the vessel after one hour?',
     'Gain is the mean reduction in distance to the first waypoint, initially 4,511 m away. All nine windows end at one hour. The results cannot establish crossing times.')
navtable(off)
para(38,360,'WP counts ordered arrivals across nine windows. Roll statistics cover the same interval for each controller. Archived field timestamps stay fixed during each window. Local conditions can vary with position.',size=9.6,leading=13,col=muted)
offa=off['arms']
sub(405,'Extra progress of full SAIL-JEPA with shared gain over physical NMPC')
a=offa['scaled_jepa_tactical']
days=sorted({case['day'] for case in off['cases']})
for x,day,label in zip((38,301,566),days,('26 November','1 December','6 December'),strict=True):
    day_rows=[c['measures'] for c in off['cases'] if c['day']==day]
    delta=mean(m['scaled_jepa_tactical']['progress_m']-m['pilot_physical']['progress_m'] for m in day_rows)
    control_stat(x,435,'< 0.1 m difference' if abs(delta)<.05 else f'{delta:+.1f} m',label+'  /  three conditions',
                 copper if delta<-.05 else muted if abs(delta)<.05 else teal)
veto_names={'corridor_edge':'corridor limit','insufficient_vmg':'insufficient forward speed','required_switch_or_dwell':'mandatory switch or dwell','not_an_established_tack':'no established tack','invalid_subgoal':'invalid subgoal','waypoint_approach':'waypoint approach','insufficient_improvement':'insufficient improvement'}
veto=sorted(a['tactical_vetoes'].items(),key=lambda z:-z[1])
reasons=', '.join(f"{veto_names.get(k,k.replace('_',' '))} ({v:,})" for k,v in veto[:3])
note(469,'Only 1 December shows a clear gain. Tactical advice never changed the chosen tack.',
     f"All {a['replay_updates']:,} context updates in this arm used replay of executed commands. The most frequent reasons for declining tactical advice were "+reasons+'.',72)
cv.showPage()

head(7,'Sensitivity checks   /   interpretation','How well do the results transfer?',
    'The main split uses distinct but interleaved dates. The forward test trains on 19–23 November and validates on 24 November. Both use the same test states on 26 November, 1 December and 6 December.')
sub(142,'Training chronology matters')
rows=[]
for method in main:
    row=[names[method]]
    for report in (E,F):
        r=scores(report)[method]
        row+=[fmt(r['position_m'],3),fmt(r['bounded_concordance_pct']),fmt(r['bounded_regret'],4)]
    rows.append(row)
table(154,['Model','Main, m','Agree, %','Regret','Forward, m','Agree, %','Regret'],[196,90,103,87,108,103,86],rows,22,(2,))
para(38,259,'Position is the 20 s RMSE. Agreement and regret use the primary bounded grid cost. The forward check also reduces the training set from 1,200 to 500 histories. Its effect cannot be assigned solely to date order.',size=9.6,leading=13,col=muted)
sub(306,'Tactical displacement error under a fixed-bearing policy')
tact={(r['method'],r['horizon_s']):r for r in E['tactical'] if r['condition']=='all'}
table(319,['Predictor','5 min, m','10 min, m','15 min, m'],
      [290,160,160,160],[[names[m]]+[fmt(tact[m,h]['position_m'],1) for h in (300,600,900)]
      for m in ['persistence','supervised','jepa']],20.5,(2,))
para(38,418,'Each horizon has 60 distinct groups. The learned head predicts a simulated heading-hold continuation under frozen forcing. It does not choose between counterfactual tack policies. Extrapolating current velocity has lower displacement RMSE at all three horizons.',size=9.6,leading=13,col=muted)
note(464,'Recommendation for the next experiment',
     'Keep v2 experimental. Validate both tack choices from the same start, with meteorological updates whose receipt times are known. Check replay performance with instrument-derived speeds and real IMU noise. The present simulation does not establish a general advantage over supervised learning or closed-loop stability.',77)
cv.showPage();cv.save()
