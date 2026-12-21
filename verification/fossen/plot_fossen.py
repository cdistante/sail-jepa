"""Render numerical verification panels from the JSON produced by verify_fossen.py."""
from math import cos, sin, radians, exp, sqrt
from pathlib import Path
import argparse
import json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

args=argparse.ArgumentParser(description=__doc__)
args.add_argument('input',type=Path)
args.add_argument('output',type=Path)
args.add_argument('--font-dir',type=Path,default=Path('/usr/share/fonts/truetype/dejavu'))
opts=args.parse_args()
data=json.loads(opts.input.read_text(encoding='utf-8'))
for name,filename in [('Body','DejaVuSans.ttf'),('Bold','DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(opts.font_dir/filename)))
c=Canvas(str(opts.output),pagesize=(490,288),invariant=True)
c.setTitle('Six-degree-of-freedom numerical verification')
c.setAuthor('SAIL-JEPA')
navy='#183C56'
ink='#243D50'
grid='#D4E1E7'
sub='#405A6B'
teal='#007770'
orange='#B84911'
blue='#285D96'
white='#FFFFFF'
c.setLineCap(1)
c.setLineJoin(1)

def text(x,y,s,size=10,color=ink,weight='Body',align='center'):
    c.setFont(weight,size)
    c.setFillColor(HexColor(color))
    {'left':c.drawString,'center':c.drawCentredString,'right':c.drawRightString}[align](x,y,s)


def line(pts,color=grid,width=.7,dash=()):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.setDash(list(dash))
    p=c.beginPath()
    p.moveTo(*pts[0])
    for xy in pts[1:]:
        p.lineTo(*xy)
    c.drawPath(p)
    c.setDash([])


def marker(x,y,color,shape='circle',r=2.2):
    c.setFillColor(HexColor(color))
    c.setStrokeColor(HexColor(color))
    if shape=='circle':
        c.circle(x,y,r,stroke=0,fill=1)
    if shape=='square':
        c.rect(x-r,y-r,2*r,2*r,stroke=0,fill=1)
    if shape=='diamond':
        p=c.beginPath()
        p.moveTo(x,y+r*1.35)
        for dx,dy in [(1.35,0),(0,-1.35),(-1.35,0)]:
            p.lineTo(x+r*dx,y+r*dy)
        p.close()
        c.drawPath(p,stroke=0,fill=1)


def key(x,y,color,label,shape='circle',dash=()):
    line([(x,y),(x+18,y)],color,1.35,dash)
    if shape:
        marker(x+9,y,color,shape)
    text(x+23,y-3.3,label,9.6,color,'Body','left')


text(3,274,'(a)  Steady sailing speed (m/s)',11.5,navy,'Bold','left')
line([(225,8),(225,282)])
ox,oy=33,138
def xy(v,angle):
    return ox+v*94*sin(radians(angle)),oy+v*94*cos(radians(angle))

for speed in [.4,.8,1.2]:
    line([xy(speed,a) for a in range(0,181)],grid,.9)
    text(ox-6,oy+speed*94-3.3,f'{speed:.1f}',9.7,sub,align='right')
for angle in [0,30,50,70,90,110,130,150,180]:
    line([(ox,oy),xy(1.2,angle)],grid,.75)
    if angle not in [0,180]:
        x,y=xy(1.31,angle)
        text(x+1.5,y-3.2,f'{angle}°',9.5,sub,align='left')
text(ox-6,oy-3.3,'0',9.7,sub,align='right')
text(ox+5,oy+119,'0°  Upwind',9.6,sub,align='left')
text(ox+5,oy-125,'180°',9.6,sub,align='left')
for i,(wind,col,shape) in enumerate([(4,blue,'circle'),(7,teal,'square'),(10,orange,'diamond')]):
    pts=[xy(row['speed_mps'],row['signed_heading_deg']) for row in data['polar']['rows']
         if row['wind_mps']==wind and row['signed_heading_deg']>0]
    line(pts,col,1.55)
    for x,y in pts:
        marker(x,y,col,shape,2.1)
    key(152,254-14*i,col,f'{wind} m/s',shape)
text(107,4,'Absolute true wind angle',10,sub)
text(239,274,'(b)  Free roll decay (deg)',11.5,navy,'Bold','left')
key(263,259,navy,'Linear model',None)
key(375,259,orange,'50 ms step','circle',(3,3))
X=lambda t:267+t/6*207
Y=lambda phi:173+22.5*(phi+1.)
for val in [-1,0,1,2]:
    y=Y(val)
    line([(267,y),(474,y)],grid if val else '#93AEBB',.75)
    text(258,y-3.2,str(val).replace('-','−'),9.5,sub,align='right')
for i in range(7):
    line([(X(i),173),(X(i),Y(2))],grid,.55)
    text(X(i),160,str(i),9.5,sub)
p=data['parameters']
w=sqrt(p['roll_stiffness_Nm_per_rad']/p['effective_roll_inertia_kg_m2'])
d=p['roll_damping_ratio']
wd=w*sqrt(1-d*d)
def exact(t):
    return 2*exp(-d*w*t)*(cos(wd*t)+d*w/wd*sin(wd*t))
line([(X(t/100),Y(exact(t/100))) for t in range(601)],navy,1.5)
r=data['roll_decay']['rows'][0]['roll_deg_every_50ms']
pts=[(X(.05*i),Y(v)) for i,v in enumerate(r[:121])]
line(pts,orange,1.2,(3,3))
for x,y in pts[::4]:
    marker(x,y,orange,'circle',1.65)
text(370,146,'Time since release (s)',9.8,sub)
line([(239,136),(486,136)])
text(239,120,'(c)  Position RMSE over 20 s (mm)',11.5,navy,'Bold','left')
key(265,105,teal,'Horizontal','square')
key(378,105,blue,'Heave','circle',(3,2))
X=lambda step:267+step/.05*207
Y=lambda mm:33+mm*2.85
for val in [0,5,10,15,20]:
    y=Y(val)
    line([(267,y),(474,y)])
    text(258,y-3.2,str(val),9.5,sub,align='right')
for val in [0,6.25,12.5,25,37.5,50]:
    x=X(val*.001)
    line([(x,33),(x,Y(20))],grid,.55)
    text(x,19,f'{val:g}',9.1,sub)
for name,col,shape,dashes in [('horizontal_m',teal,'square',()),('heave_m',blue,'circle',(3,2))]:
    pts=[(X(s['step_s']),Y(1000*s['rms'][name])) for s in data['refinement']['errors_against_reference']]
    line(pts,col,1.6,dashes)
    for x,y in pts:
        marker(x,y,col,shape,2.3)
text(371,4,'Integration step (ms)',9.8,sub)
c.save()
