"""Render the manuscript heatmap from the displayed single-run ablation scores.

Requires reportlab. Uses Times New Roman if installed, otherwise Times-Roman.
"""
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from pathlib import Path
from decimal import Decimal
root = Path(__file__).resolve().parents[1]
src = root/'tables/ablations.tex'
fonts = ['Times-Roman', 'Times-Bold']
fontdir = Path('/System/Library/Fonts/Supplemental')
if (fontdir/'Times New Roman Bold.ttf').exists() and (fontdir/'Times New Roman.ttf').exists():
    fonts = ['TNR', 'TNRBold']
    for key, suffix in zip(fonts, ['', ' Bold']):
        pm.registerFont(TTFont(key, str(fontdir/('Times New Roman'+suffix+'.ttf'))))
rows=[[Decimal(n.strip()) for n in l.strip().rstrip('\\').split('&')[1:]] for l in src.read_text().splitlines() if '&' in l and not l.startswith('Method')]
assert len(rows)==8 and all(len(r)==5 for r in rows)
W,H=451,188
c=Canvas(str(root/'figures/ablation_heatmap.pdf'),pagesize=(W,H))
c.setTitle('Qwen3.5 component ablations')
ink='#132337';gray='#39495b'
def rect(x,y,w,h,col):
    if isinstance(col,str): c.setFillColor(col)
    else: c.setFillColorRGB(*col)
    c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def text(x,y,s,size=9.5,b=False,col=ink,left=False):
    c.setFillColor(col);c.setFont(fonts[int(b)],size)
    (c.drawString if left else c.drawCentredString)(x,H-y,s)
def shade(v):
    base=(.982,.983,.98)
    dest=(.073,.247,.49) if v<0 else (.76,.303,.023)
    a=min(1,abs(float(v))/16)**.77
    return tuple(u+(p-u)*a for p,u in zip(dest,base))
def signed(d):
    return ('+' if d>0 else '−' if d<0 else '')+f'{abs(d):.2f}'
X=112; w=(W-X)/5
def mid(j):return X+(j+.5)*w
rect(0,1,W,1,ink)
text(4,21,'Qwen3.5',10.5,True,left=True)
for j,l,u in [(0,'Terminal-','Bench 2.1'),(3,'SkillsBench',''),(4,'Automation-','Bench')]:
    text(mid(j),13 if u else 19,l,9.6,True)
    if u:text(mid(j),24,u,9.6,True)
text(X+2*w,12,'ClawArena-Team',9.8,True)
rect(X+w+4,15,2*w-8,.45,'#8c99a6')
for j,l in [(1,'All rounds'),(2,'Audio')]:text(mid(j),25,l,9.2)
rect(0,29,W,18,'#e9eef4');rect(0,29,W,.65,ink);rect(0,46.5,W,.55,ink)
text(4,41.6,'FCD reference (%)',10,True,left=True)
for j,v in enumerate(rows[0]):text(mid(j),41.6,str(v),10.5,True)
names=['No error trigger','No loop trigger','Fixed recovery strength','Temperature only','Presence penalty only','Shared phase parameters','No error typing']
for i,r in enumerate(rows[1:]):
    y=48+i*15
    text(4,y+10.4,names[i],9.25,False,ink,True)
    if i:rect(0,y-.45,X-3,.35,'#c8d0d8')
    for j,v in enumerate(r):
        d=v-rows[0][j];col=shade(d)
        rect(X+j*w+.4,y,w-.8,14.2,col)
        fg='#ffffff' if d<=-8 else '#0c1a2b'
        text(mid(j),y+10.4,f'{v} ({signed(d)})',9.35,abs(d)>=8,fg)
rect(0,153.3,W,.65,ink)
text(4,166,'Score (%)',9.5,True,left=True)
text(4,178,'(Change from FCD in percentage points)',9.1,False,gray,True)
x=185; span=258
for i in range(256):rect(x+span*i/256,162,span/256+.35,7,shade(-16+28*i/255))
for v in [-16,-12,-8,-4,0,4,8,12]:
    px=x+(v+16)*span/28
    rect(px-.24,169,.48,2.7,gray)
    text(px,181,('+' if v>0 else '')+str(v).replace('-','−'),8.6,v==0)
c.save()
