"""Register two small Automation-only revisions and fixed domain-balanced task sets."""
import copy,json,random
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');A=ROOT/'artifacts';RUN=A/'automation_tune_round485_20261102';RUN.mkdir(exist_ok=True)
if (RUN/'registration.json').exists():raise SystemExit('Already registered')
old=A/'experiment_completion_round480_20261101'
canonical=[x['name'] for x in json.loads((A/'automationbench_search_round468_20261101/inventory.json').read_text())['tasks']]
phases={'pilot':[],'confirmation':[],'remaining':[]}
for domain in ['sales','marketing','operations','support','finance','hr']:
    tasks=sorted(t for t in canonical if t.startswith(domain+'.'));random.Random(485).shuffle(tasks)
    for phase,subset in [('pilot',tasks[:6]),('confirmation',tasks[6:12]),('remaining',tasks[12:])]:phases[phase]+=subset
variants={'empty_search':dict(empty_cycles=2),'empty_search_thought':dict(empty_cycles=2,thought_guard=dict(chunk_tokens=4096,long_tokens=12288,temperature=.9,presence=.5))}
jobs=[]
for tag in ['qwen35','glm']:
    original=old/'sources'/tag/'gateway_source';source=RUN/'sources'/tag/'gateway_source'
    for package in ['scripts','power_agent']:
        dest=source/package;dest.mkdir(parents=True,exist_ok=True)
        for p in (original/package).iterdir():
            q=dest/p.name
            if p.name=='__pycache__':continue
            if package=='scripts' and p.name=='clawarena_paired_proxy_round307.py':
                s=p.read_text();s=s.replace("feedback_plan=audit.get('progress_plan')","feedback_plan=audit.get('progress_plan')\n    thought_guard=(feedback_plan or {}).get('thought_guard')")
                marker='        sampling = dict(**params, max_new_tokens=requested'
                insert="        if thought_guard:\n            from power_agent.automationbench_recovery_round485 import guarded_stage\n            params,stage,requested,stops=guarded_stage(generated,thinking,params,stage,requested,stops,THINK_END,thought_guard)\n"
                assert marker in s;s=s.replace(marker,insert+marker)
                marker="        if stage=='short_thought' and reason=='length' and len(ids)==requested:"
                assert marker in s;s=s.replace(marker,"        if thought_guard and thinking and reason=='length' and len(ids)==requested:\n            continue\n"+marker)
                q.write_text(s)
            else:q.symlink_to(p)
    for name,tuning in variants.items():
        # First establish both mechanisms on Qwen3.5; transfer the combined recipe to GLM.
        if tag=='glm' and name!='empty_search_thought':continue
        template=old/'jobs'/('qwen35_automationbench_auto_typed_balanced_p2468_no_loop_s111' if tag=='qwen35' else 'glm_automationbench_auto_typed_balanced_p2468_s111')/'job.json'
        j=json.loads(template.read_text());j.update(automation468=copy.deepcopy(json.loads((A/'automationbench_full_candidate_round470_20261101/shards/0/job.json').read_text())['automation468']),automation485=tuning,policy='auto_typed_balanced_p2468',source=str(source),concurrency=3 if tag=='qwen35' else 4,shared_physical_slots=False,reused={})
        # Use canonical task ordering in seed construction even in a pilot.
        j['seed_tasks']=canonical
        for phase in phases:
            f=RUN/'jobs'/f'{tag}_{name}_{phase}_s111';f.mkdir(parents=True,exist_ok=True);spec=copy.deepcopy(j);spec.update(id=f.name,folder=str(f),tasks=phases[phase],port=39100+len(jobs))
            (f/'job.json').write_text(json.dumps(spec,indent=2));jobs.append(dict(id=f.name,model=tag,variant=name,phase=phase,folder=str(f),spec=str(f/'job.json'),planned=len(spec['tasks'])))
# Task identity -> sampling ordinal must be identical to the frozen primary evaluation.
entry=(ROOT/'scripts/automation_tune_gateway_round485.py').read_text();needle="assert 'automationbench_recovery_round485' in source"
entry=entry.replace(needle,needle+"\nsource=source.replace(\"core,transport=host.core,host.transport\",\"core,transport=host.core,host.transport\\nhost.names={name:i+1 for i,name in enumerate(JOB['seed_tasks'])}\")")
(ROOT/'scripts/automation_tune_gateway_round485.py').write_text(entry)
reg=dict(at=__import__('time').time(),seed=111,phases=phases,jobs=jobs,variants=variants,canonical_tasks=canonical,models=['qwen35','glm'],scope='AutomationBench only; existing evaluation specs and outcomes remain intact',budget=dict(max_agent_steps=50,max_reply_tokens=65536,context_tokens=262144),selection='Fixed pilot and disjoint confirmation; compare same-task reward and strict success with existing base and frozen main. No selection by earlier task failures.')
(RUN/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps([(x['id'],x['planned']) for x in jobs]))
