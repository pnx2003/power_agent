import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
R=Path(__file__).resolve().parents[1];D=json.loads((R/'data/results_snapshot.json').read_text());C=D['cells'];(R/'tables').mkdir(exist_ok=True)
from render_three_seed import CLAW_CONFIRM_FCD_MEAN, CLAW_CONFIRM_STATIC_MEAN

# Paired 3-seed confirmation values for ClawArena matched-static comparison in Table 2.
claw_cells = {}

def c(model,bench,method,key='mean',fmt='pct'):
 cell='|'.join([model,bench,method])
 if key=='mean' and cell in claw_cells:
  return f'{100*claw_cells[cell]:.2f}'
 x=C.get(cell)
 if not x:return ''
 v=x.get(key)
 value=f'{100*v:.2f}' if fmt=='pct' else str(v)
 return value
def table(name,header,rows,cols):
 text='\\begin{tabular}{'+cols+'}\n\\toprule\n'+header+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(row)+' \\\\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n';(R/'tables'/name).write_text(text)
models=[('qwen35','Qwen3.5'),('qwen36','Qwen3.6'),('glm','GLM-5.3')]
rows=[]
for model,name in models:
 for method in ['Base','FCD']:
  rows.append([name if method=='Base' else '',method,c(model,'TB2.1',method),c(model,'ClawArena-Team',method),c(model,'SkillsBench',method),c(model,'AutomationBench',method)])
table('main_results.tex',r'Backbone & Method & TB2.1 & ClawArena-Team & SkillsBench & AutomationBench',rows,'llrrrr')
methods=['Base','Static anchor','FCD','Sentry','Sentinel','GWA'];rows=[]
# Only Table 2 uses the paired confirmation arms. Their aggregate scores
# do not supply a non-audio split for this comparison.
confirmation = {'Static anchor': CLAW_CONFIRM_STATIC_MEAN, 'FCD': CLAW_CONFIRM_FCD_MEAN}
for m in methods:
 non_audio = '--' if m in confirmation else c('qwen35','ClawNonAudio',m)
 overall = f'{100*confirmation[m]:.2f}' if m in confirmation else c('qwen35','ClawArena-Team',m)
 rows.append(['Matched static' if m=='Static anchor' else m,c('qwen35','TB2.1',m),c('qwen35','SkillsBench',m),non_audio,overall,c('qwen35','AutomationBench',m),c('qwen35','AutomationBench',m,'rate')])
table('baselines.tex',r'Method & TB2.1 & SkillsBench & Claw: non-audio & Claw: all & Auto: reward & Auto: success',rows,'lrrrrrr')
rows=[]
ablation_methods=['FCD','w/o error trigger','w/o loop trigger','w/o adaptive strength','temperature only','presence only']
ablation_methods += [m for m in ['shared phase parameters','untyped error recovery'] if 'qwen35|AutomationBench|'+m in C]
for m in ablation_methods:
 rows.append(['FCD reference' if m=='FCD' else m,c('qwen35','TB2.1',m),c('qwen35','ClawArena-Team',m),c('qwen35','ClawAudio',m),f"{100*json.loads((R/'data/ablation_reference.json').read_text())['qwen35|SkillsBench|FCD']['mean']:.2f}" if m=='FCD' else c('qwen35','SkillsBench',m),c('qwen35','AutomationBench',m)])
table('ablations.tex',r'Method & TB2.1 & Claw: all & Claw: audio & SkillsBench & AutomationBench',rows,'lrrrrr')
rows=[]
for model,name in models:
 for method in ['Base','FCD']:
  rows.append([name if method=='Base' else '',method,c(model,'ClawNonAudio',method),c(model,'ClawAudio',method),c(model,'ClawArena-Team',method)])
table('claw_breakdown.tex',r'Backbone & Method & Non-audio (121) & Audio (131) & All rounds (252)',rows,'llrrr')
rows=[]
for row in D['domains']:
 rows.append([row['domain'].capitalize(),f"{100*row['Base']['mean']:.2f}",f"{100*row['FCD']['mean']:.2f}",str(row['Base']['passed']),str(row['FCD']['passed'])])
table('automation_domains.tex',r'Domain & Base reward & FCD reward & Base successes & FCD successes',rows,'lrrrr')
rows=[]
for method in ['Base','FCD','Sentry','Sentinel','GWA']:
 x=C.get('qwen35|AutomationBench|'+method,{});cost=x.get('cost',{})
 def costfmt(k,scale=1):return f'{cost[k]/scale:.2f}' if k in cost else ''
 rows.append([method,c('qwen35','AutomationBench',method,'rate'),costfmt('input_tokens',1000),costfmt('output_tokens',1000),costfmt('num_physical_calls'),costfmt('num_tool_calls')])
table('cost.tex',r'Method & Success & Input (k) & Output (k) & Generation calls & Tool calls',rows,'lrrrrr')
# Scalar macros keep prose and tables synchronized with the same snapshot.
macros={}
for model,prefix in [('qwen35','Q'),('qwen36','V'),('glm','G')]:
 for bench,short in [('ClawArena-Team','Claw'),('ClawAudio','Audio'),('TB2.1','TB'),('SkillsBench','Skills')]:
  for method,tag in [('Base','Base'),('FCD','Ours')]:
   value=c(model,bench,method)
   if value:macros[prefix+short+tag]=value
for model,prefix in [('qwen35','Q'),('qwen36','V')]:
 for method,tag in [('Base','Base'),('FCD','Ours')]:
  macros[prefix+'Auto'+tag]=c(model,'AutomationBench',method);macros[prefix+'Auto'+tag+'Success']=c(model,'AutomationBench',method,'rate')
skill_ref=json.loads((R/'data/ablation_reference.json').read_text())['qwen35|SkillsBench|FCD']
macros['SkillsAblationReference']=f"{100*skill_ref['mean']:.2f}"
for method,key in [('temperature only','SkillsTemperatureOnly'),('presence only','SkillsPresenceOnly'),('w/o adaptive strength','SkillsNoAdaptive'),('w/o loop trigger','SkillsNoLoop')]:macros[key]=c('qwen35','SkillsBench',method)
macros['SkillsFixedPresence']='0.3' if 'coupled_recovery' in str(skill_ref.get('sources',[])) else '1.0'
(R/'numbers.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(6.5,2.0));xs=list(range(3));width=.32
base=[C[m+'|ClawAudio|Base']['mean']*100 for m,_ in models];ours=[100*claw_cells.get(m+'|ClawAudio|FCD',C[m+'|ClawAudio|FCD']['mean']) for m,_ in models]
a=ax.bar([x-width/2 for x in xs],base,width,color='#AAB7C4',label='Base');b=ax.bar([x+width/2 for x in xs],ours,width,color='#2563A6',label='FCD')
for bars in [a,b]:
 for rect in bars:ax.text(rect.get_x()+rect.get_width()/2,rect.get_height()+1,f'{rect.get_height():.1f}',ha='center',va='bottom',fontsize=8)
ax.set_xticks(xs,['Qwen3.5','Qwen3.6','GLM-5.3']);ax.set_ylim(0,85);ax.set_ylabel('Execution success (%)');ax.legend(loc='upper left',frameon=False,ncol=2);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);fig.tight_layout(pad=.7);fig.savefig(R/'figures/audio_results.pdf');fig.savefig(R/'figures/audio_results.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.6,2.25));ax.set_xlim(0,12);ax.set_ylim(0,4.1);ax.axis('off')
def box(x,y,w,h,text,color):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.12,rounding_size=.12',facecolor=color,edgecolor='#536275',linewidth=.9));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9.1,linespacing=1.2)
def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,lw=1,color='#536275'))
box(.2,1.35,2.15,1.1,'Public feedback\nTool failures /\nrepeated outcomes','#EEF2F6');box(3.0,1.35,2.35,1.1,'Recovery state\nPressure +\nfinite window','#E3EEF9');box(6.05,2.1,2.55,1.1,'Thought sampling\nExplore after\nstalled execution','#DBEAFE');box(6.05,.35,2.55,1.1,'Action sampling\nExecution anchor /\nprecision repair','#DCF2E8');box(9.35,1.35,2.2,1.1,'One action\nExecute and\nobserve result','#EEF2F6')
arrow((2.48,1.9),(2.85,1.9));arrow((5.48,2.0),(5.93,2.6));arrow((5.48,1.7),(5.93,.9));arrow((8.73,2.6),(9.23,2.05));arrow((8.73,.9),(9.23,1.7));ax.plot([10.45,10.45,1.3,1.3],[1.2,.05,.05,1.2],color='#536275',lw=.9);arrow((1.3,.4),(1.3,1.22));ax.text(5.7,3.72,r'$q(v\mid h)\;\propto\;p_0(v\mid h)^{\alpha(h)}\,\exp[-\lambda(h)c(v,h)]$',ha='center',va='center',fontsize=11)
fig.tight_layout(pad=.1);fig.savefig(R/'figures/method_overview.pdf',bbox_inches='tight');fig.savefig(R/'figures/method_overview.png',dpi=180,bbox_inches='tight');plt.close(fig)
print('Rendered six tables, scalar macros, and two figures.')

# Completed-run diagnostics use the selected task outcomes and matching runtime intervals.
X=json.loads((R/'data/runtime_diagnostics.json').read_text())
rows=[['Unfinished thought at response limit',f"{X['unfinished_thought_tasks']}/600 ({100*X['unfinished_thought_fraction']:.2f}\\%)"],
 ['Recovery inactive at thought cutoff',f"{X['unfinished_inactive']}/{X['unfinished_thought_tasks']} ({100*X['unfinished_inactive']/X['unfinished_thought_tasks']:.2f}\\%)"],
 ['Recovery active at thought cutoff',f"{X['unfinished_active']}/{X['unfinished_thought_tasks']} ({100*X['unfinished_active']/X['unfinished_thought_tasks']:.2f}\\%)"],
 ['Agent reaches the 50-step limit',f"{X['step_limit_tasks']}/600 ({100*X['step_limit_tasks']/600:.2f}\\%)"],
 ['Tasks with an empty search result',f"{X['tasks_with_empty_search']}/600 ({100*X['tasks_with_empty_search']/600:.2f}\\%)"],
 ['Empty search observations',f"{X['empty_search_observations']:,}"]]
table('automation_diagnostics.tex','Observed event & Count',rows,'lr')
extra={'AutoUnfinished':X['unfinished_thought_tasks'],'AutoUnfinishedPct':f"{100*X['unfinished_thought_fraction']:.2f}",'AutoUnfinishedInactive':X['unfinished_inactive'],'AutoUnfinishedActive':X['unfinished_active'],'AutoEmptySearchTasks':X['tasks_with_empty_search']}
for method,prefix in [('FCD','QAutoCost'),('Sentinel','SentinelAutoCost')]:
 cost=C['qwen35|AutomationBench|'+method]['cost']
 for field,name,scale in [('input_tokens','Input',1000),('output_tokens','Output',1000),('num_physical_calls','Calls',1),('num_logical_replies','Replies',1)]:extra[prefix+name]=f'{cost[field]/scale:.2f}'
for method,prefix in [('w/o adaptive strength','AutoNoAdaptive'),('w/o loop trigger','AutoNoLoop'),('temperature only','AutoTemperature')]:
 cell=C.get('qwen35|AutomationBench|'+method)
 if cell:
  extra[prefix+'Mean']=f"{100*cell['mean']:.2f}"
  extra[prefix+'Full']=cell['passed']
with (R/'numbers.tex').open('a') as f:
 for name,value in extra.items():f.write('\\newcommand{\\'+name+'}{'+str(value)+'}\n')

if (R/'data/three_seed_results.json').exists():
 from render_three_seed import render
 render()
