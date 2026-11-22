"""Compare live candidate outcomes with every registered Skills ablation."""
import csv
import json
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/skills_qualification_round460_20261101'
NEW=ROOT/'artifacts/paper_skills_round458_20261101'
ABLATIONS=('ablate_skills_no_loop404','ablate_skills_temperature_only404','ablate_skills_presence_only404','ablate_skills_no_adaptive404','ablate_skills_no_error_trigger404','typed_no_loop','ablate_adaptive_strength','ablate_precision_action')
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def scores(p,arm=None):
    result={}
    for x in read(p).get('rows',[]):
        if x.get('valid') and x.get('reward') is not None and (not arm or x.get('arm')==arm):result.setdefault(x['task'],x['reward'])
    return result

def main():
    reg=read(NEW/'registration.json');supp=read(RUN/'registration.json').get('jobs',[]);pairs=[];gates=[]
    for model in ['qwen35','qwen36']:
        for phase in ['pilot','confirmation']:
            jobs=[j for j in reg['jobs'] if j['kind']=='skills' and j['id'].startswith(model+'_') and j['phase']==phase]
            controls=[j for j in jobs if j['control']]+[j for j in supp if j['tag']==model and j['phase']==phase]
            for c in [j for j in jobs if not j['control']]:
                s=scores(Path(c['folder'])/'manifest.json');checks=[]
                for b in controls:
                    t=scores(Path(b['folder'])/'manifest.json');common=sorted(s.keys()&t.keys());complete=len(common)==c['planned']
                    delta=sum(s[x]-t[x] for x in common)/len(common) if common else None
                    passed=complete and delta>0 and sum(s[x]==1 for x in common)>=sum(t[x]==1 for x in common)
                    row=dict(model=model,stage=phase,candidate=c['policy'],control=b['policy'],n=len(common),delta_reward=delta,complete=complete,passed=passed,comparison='fresh_same_seed_same_tasks')
                    pairs.append(row);checks.append(row)
                registered={j['policy'] for j in controls}
                required=read(RUN/'registration.json').get('ablations',list(ABLATIONS))
                missing=sorted(set(required)-registered)
                ready=not missing and all(x['complete'] for x in checks)
                passed=ready and all(x['passed'] for x in checks)
                gate=dict(at=time.time(),model=model,candidate=c['policy'],stage=phase,passed=passed,complete=ready,missing_registered_ablations=missing,checks=checks)
                destination=RUN/'gates'/model/c['policy']/(phase+'.json');destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(json.dumps(gate,indent=2)+'\n');gates.append(gate)
    with (ROOT/'artifacts/recovery_round457_20261101/results/all_results.csv').open(encoding='utf-8-sig') as f:history=list(csv.DictReader(f))
    fresh=[j for j in reg['jobs'] if j['kind']=='skills' and j['phase']=='pilot' and not j['control']]
    seen=set()
    for b in history:
        if b['benchmark']!='SkillsBench' or b['model']!='Qwen3.5' or not any(n in b['method'] for n in ['ablate','no_loop','fixed_','main_skills']):continue
        p=Path(b['source']);p=p/'manifest.json' if p.is_dir() else p
        if not p.is_file() or str(p) in seen:continue
        seen.add(str(p));t=scores(p,arm='base' if 'skillsbench_official_round312' in str(p) else None)
        for c in fresh:
            if not c['id'].startswith('qwen35_'):continue
            s=scores(Path(c['folder'])/'manifest.json');common=s.keys()&t.keys()
            if common:pairs.append(dict(model='qwen35',stage='pilot',candidate=c['policy'],control=b['method'],n=len(common),delta_reward=sum(s[x]-t[x] for x in common)/len(common),complete=False,passed=False,comparison='historical_diagnostic_seed_'+b['seed']))
    with (RUN/'paired_comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    (RUN/'summary.json').write_text(json.dumps(dict(at=time.time(),qualified=[dict(model=g['model'],candidate=g['candidate'],stage=g['stage']) for g in gates if g['passed']],gates=gates,rule='All fresh base/static/old-main and all registered ablations and historical-family static controls must be complete on identical tasks and seed; mean reward strictly higher and full-pass count no lower. Historical comparisons are development diagnostics only.'),indent=2)+'\n')
    print('Qualified',[(g['model'],g['candidate']) for g in gates if g['passed']])
if __name__=='__main__':main()
