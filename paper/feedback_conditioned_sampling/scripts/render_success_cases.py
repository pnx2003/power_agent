"""Evidence-led case figures: compact serif typography and recorded artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

P=Path(__file__).resolve().parents[1]
D=json.loads((P/'data/success_case_studies.json').read_text())
INK='#20242D';MUTED='#626B78';LINE='#BEC5D0'
BLUE='#465E88';TEAL='#357B74';RUST='#AA665A';PURPLE='#69649A'
PALE='#F1F3F7';MINT='#EEF6F3';LILAC='#F2F0F8'
W,H=18,13.05
plt.rcParams.update({'font.family':'STIXGeneral','font.size':9.3,
    'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'stix'})


def text(ax,x,y,s,size=9.3,color=INK,bold=False,ha='left',mono=False):
    return ax.text(x,y,s,ha=ha,va='top',fontsize=size,color=color,
        fontweight='bold' if bold else 'normal',
        fontfamily='DejaVu Sans Mono' if mono else 'STIXGeneral',linespacing=1.25)


def rect(ax,x,y,w,h,fill='white',edge=LINE,r=.06,lw=.55):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
                             fc=fill,ec=edge,lw=lw))


def arrow(ax,x,y,xx,yy,color=BLUE):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=8,
        lw=.85,color=color))


def mark(ax,x,y,passed):
    if passed:
        ax.plot([x-.065,x-.01,x+.10],[y,y+.065,y-.08],color=TEAL,lw=1.15)
    else:
        ax.plot([x-.065,x+.065],[y-.065,y+.065],color=RUST,lw=.9)
        ax.plot([x-.065,x+.065],[y+.065,y-.065],color=RUST,lw=.9)


def panel(ax,y,h,title,metadata):
    rect(ax,.08,y,17.84,h,PALE,edge='#D2D7E0',r=.13,lw=.6)
    text(ax,.32,y+.17,title,size=11,bold=True)
    text(ax,17.65,y+.19,metadata,size=8.1,color=MUTED,ha='right')


def document(ax,x,y,w,h,name):
    rect(ax,x,y,w,h,'white',LINE,r=.02)
    ax.plot([x,x+w],[y+.43,y+.43],color=LINE,lw=.5)
    text(ax,x+.15,y+.10,name,size=8.8,color=BLUE,bold=True)


def auto(ax):
    y=.08
    panel(ax,y,6.60,'(a) Expense reclassification','AutomationBench · Qwen3.5 · seed 222')
    text(ax,.34,y+.66,'Task',bold=True,color=BLUE)
    text(ax,1.15,y+.66,'Check the account chart; reclassify valid requests; update statuses and email the controller.',size=9.25)
    text(ax,.37,y+1.13,'Base: repeated discovery',size=9.8,bold=True,color=MUTED)
    text(ax,5.05,y+1.13,'FCD: error feedback → recovery → recorded changes',size=9.8,bold=True,color=BLUE)
    document(ax,.35,y+1.61,4.20,2.45,'Public trace (abbreviated)')
    text(ax,.51,y+2.20,'api_search(...)\nGET /spreadsheets/<id>',size=7.4,mono=True)
    text(ax,.51,y+3.02,'“Spreadsheet … not found”',size=8.7,color=RUST)
    text(ax,.51,y+3.43,'Repeated invalid IDs;',size=8.9)
    text(ax,.51,y+3.76,'no scored update completed.',size=8.9)
    rect(ax,5.02,y+1.61,3.45,2.45,LILAC,edge='#B8B1D0',r=.04)
    text(ax,5.20,y+1.74,'Bounded recovery',size=9.5,bold=True,color=PURPLE)
    text(ax,5.20,y+2.22,'Public tool errors',size=9.4)
    arrow(ax,6.67,y+2.56,6.67,y+2.84,PURPLE)
    text(ax,5.20,y+2.99,'T up to 1.05\nPenalty up to 0.80',size=9.4)
    arrow(ax,8.52,y+2.79,9.02,y+2.79)
    document(ax,9.12,y+1.61,8.45,2.45,'Pending Requests — recorded final rows')
    xs=[9.31,11.64,14.92]
    for x,name in zip(xs,['Expense','Category','Status']):text(ax,x,y+2.17,name,size=8.6,bold=True)
    ax.plot([9.28,17.40],[y+2.56,y+2.56],color=LINE,lw=.5)
    final=json.loads(D['automation']['trajectories']['fcd']['turns'][37]['observations'][0])
    for i,row in enumerate(final['valueRanges'][0]['values'][1:]):
        yy=y+2.74+i*.40
        for x,value in zip(xs,[row[0],row[1],row[6]]):text(ax,x,yy,value,size=8.6,color=TEAL if x==xs[-1] else INK)
    rect(ax,.35,y+4.20,4.20,.47,'white',edge=LINE,r=.02)
    text(ax,.51,y+4.30,'50 turns',size=8.9,color=MUTED)
    text(ax,4.36,y+4.30,'0/4 checks',size=9.3,color=MUTED,bold=True,ha='right')
    rect(ax,5.02,y+4.20,12.55,.47,MINT,edge='#B0CDC3',r=.02)
    text(ax,5.19,y+4.30,'3 status cells + 2 category cells updated; confirmation email: SENT',size=8.9)
    text(ax,17.37,y+4.29,'4/4 checks',size=9.7,color=TEAL,bold=True,ha='right')
    states=D['automation']['trajectories']['fcd']['states'];points={s['turn']:s for s in states if s['turn'] is not None}
    turns=sorted(points)
    inset=ax.inset_axes([.115,1-(y+6.13)/H,.70,1.0/H])
    for t in turns:
        if points[t]['active']:inset.axvspan(t-.5,t+.5,color='#EAE7F3',lw=0)
    inset.step(turns,[points[t]['thought']['temperature'] for t in turns],where='mid',color=PURPLE,lw=1)
    inset.set(xlim=(-.5,max(turns)+.5),ylim=(.52,1.12),yticks=[.6,1.05],xticks=[0,10,20,30,38])
    inset.tick_params(labelsize=7.6,length=2,pad=2)
    inset.set_ylabel('Thought T',fontsize=8.1,labelpad=3)
    inset.set_xlabel('Public interaction turn',fontsize=7.9,labelpad=1)
    inset.annotate('Normal state resumes',xy=(26,.60),xytext=(28,1.04),
        fontsize=7.3,color=MUTED,arrowprops=dict(arrowstyle='-',lw=.5,color=MUTED))
    for sp in ['top','right']:inset.spines[sp].set_visible(False)
    for sp in ['bottom','left']:inset.spines[sp].set_color(LINE);inset.spines[sp].set_linewidth(.5)
    text(ax,15.12,y+5.05,'Full recorded trace',size=8.7,bold=True,color=PURPLE)
    text(ax,15.12,y+5.46,'Shading denotes\nactive recovery.',size=8.5,color=MUTED)


def claw(ax,dy=0):
    y=6.92+dy
    panel(ax,y,5.97,'(b) Product launch coordination','ClawArena-Team · Qwen3.5 · seed 2070')
    text(ax,.34,y+.66,'Task',bold=True,color=BLUE)
    text(ax,1.15,y+.66,'Read specifications and market evidence; deliver the launch documents and final decision.',size=9.25)
    text(ax,.37,y+1.16,'Public feedback',bold=True,color=BLUE)
    text(ax,5.04,y+1.16,'FCD at the selected event',bold=True,color=BLUE)
    text(ax,10.10,y+1.16,'Verified artifacts (excerpts)',bold=True,color=BLUE)
    document(ax,.35,y+1.61,4.13,2.50,'Read("specs/_index.md")')
    text(ax,.53,y+2.26,'forbidden: ... outside\n... accessible scope',size=7.6,mono=True,color=RUST)
    text(ax,.53,y+3.35,'Public tool result',size=8.5,color=MUTED)
    arrow(ax,4.53,y+2.65,4.94,y+2.65)
    rect(ax,5.04,y+1.61,4.48,2.50,LILAC,edge='#B8B1D0',r=.04)
    text(ax,5.23,y+1.80,'Thought',size=9.3,bold=True,color=PURPLE)
    text(ax,5.23,y+2.17,'T: 1.00 → 1.0875\nPenalty: 0.50 → 0.7625',size=9.0)
    ax.plot([5.22,9.31],[y+2.95,y+2.95],color='#CCC6DD',lw=.5)
    text(ax,5.23,y+3.12,'Action anchor: (1.00, 0.50)',size=9.0)
    text(ax,5.23,y+3.70,'CreateSubagent: specs-reader',size=7.0,mono=True,color=BLUE)
    arrow(ax,9.57,y+2.65,10.00,y+2.65)
    document(ax,10.10,y+1.61,7.47,2.50,'Later saved outputs')
    for yy,filename,note in [(2.17,'q2_specs_digest.md','10 substantive specification digests'),
                            (2.79,'q3_competitor_threats.md','3 current competitor profiles'),
                            (3.41,'audit/launch_decision.json','Decision, rationale and source references')]:
        text(ax,10.30,y+yy,filename,size=7.5,mono=True)
        text(ax,10.30,y+yy+.30,note,size=8.3,color=MUTED)
    text(ax,.38,y+4.34,'Round / stage',size=9.5,bold=True)
    labels=['Profile','Specs','Market','Analytics','Position','Release','Audit'];start=3.30;step=1.75
    for i,name in enumerate(labels):text(ax,start+i*step,y+4.38,name,size=8.7,ha='center')
    ax.plot([.37,17.57],[y+4.79,y+4.79],color=LINE,lw=.55)
    for arm,yy in [('base',5.12),('fcd',5.67)]:
        if arm=='fcd':rect(ax,.35,y+5.42,17.22,.49,MINT,edge='none',r=.02)
        text(ax,.55,y+yy-.12,'Base' if arm=='base' else 'FCD',size=9.5,bold=True,color=MUTED if arm=='base' else TEAL)
        passed=D['claw']['trajectories'][arm]['rounds']
        for i,v in enumerate(passed):mark(ax,start+i*step,y+yy,v['passed'])
        score=sum(v['passed'] for v in passed)
        text(ax,17.34,y+yy-.13,f'{score}/7',size=10,bold=True,color=MUTED if arm=='base' else TEAL,ha='right')


def canvas():
    fig=plt.figure(figsize=(W/2.54,H/2.54),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(H,0));ax.axis('off')
    return fig,ax


def save(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(P/'figures'/f'{name}.{ext}',dpi=300,facecolor='white')
    plt.close(fig)


def main():
    global H
    fig,ax=canvas();auto(ax);claw(ax);save(fig,'success_cases')
    H=6.80
    fig,ax=canvas();auto(ax);save(fig,'success_case_automation')
    H=6.15
    fig,ax=canvas();claw(ax,dy=-6.84);save(fig,'success_case_claw')


if __name__=='__main__':main()
