"""Register frozen, hypothesis-driven Skills pilots for Qwen3.5 and GLM."""
import copy
from dataclasses import asdict
from pathlib import Path
import random
import shutil
import sys
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write
from scripts.queue_experiments_round455 import RUN,PY
from power_agent.skills_mainline_round455 import POLICIES,install


def prepare():
    from power_agent import progress_sampling_round355 as module
    install(module)
    reg=read(RUN/'registration.json')
    if reg.get('skills455_registered'):return
    for model in ['qwen3.5','glm']:
        target=RUN/model/'skills';target.mkdir(parents=True,exist_ok=True)
        if model=='qwen3.5':
            original=ROOT/'artifacts/eight_node_round428_20261030/skills_adaptation'
            reference=ROOT/'artifacts/main_method_research_round445_20261031/source'
            cfg=read(ROOT/'artifacts/main_method_research_round445_20261031/registration.json')['skills']
            canonical=cfg['canonical_tasks'];pilot=cfg['pilot'];seed=333
            controls=dict(base=cfg['base_folder'],static=cfg['static_folder'])
            common=copy.deepcopy(read(original/'plan.json'))
        else:
            original=ROOT/'artifacts/glm_baselines_round403_20261027';reference=original
            base=read(original/'jobs/skillsbench_fixed_base_s777/job.json');canonical=base['tasks'];seed=777
            good=sorted({r['task'] for r in read(original/'jobs/skillsbench_fixed_base_s777/manifest.json')['rows'] if r.get('valid')})
            random.Random(455).shuffle(good);pilot=good[:24];assert len(pilot)==24
            controls=dict(base=str(original/'jobs/skillsbench_fixed_base_s777'),static=str(original/'jobs/skillsbench_fixed_base_s777'))
            common=None
        remaining=[t for t in canonical if t not in pilot];random.Random(456).shuffle(remaining)
        confirmation=remaining[:12];full=remaining[12:]
        write(target/'protocol.json',dict(model=model,seed=seed,canonical=canonical,pilot=pilot,confirmation=confirmation,full=full,
            controls=controls,hypothesis='Retain public error/repetition triggers, adaptive pressure and thought/action split; bound exploration around a colder anchor.',
            gate='First valid official results, same-task comparison; strictly more full passes and mean>=both controls; then disjoint12-task confirmation; full only after both stages pass.',
            selection='Development pilots are exploratory, not a confirmatory result. No reward-based task selection; first valid scores retained.'))
        source=target/'source'
        for kind in ['gateway_source','terminal_source']:
            if not (source/kind).exists():
                shutil.copytree(reference/kind,source/kind,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.log'))
            shutil.copy2(ROOT/'power_agent/skills_mainline_round455.py',source/kind/'power_agent/skills_mainline_round455.py')
            shutil.copy2(ROOT/'power_agent/main_experiment_components_round404.py',source/kind/'power_agent/main_experiment_components_round404.py')
            p=source/kind/'power_agent/progress_sampling_round355.py';s=p.read_text()
            s+='\nimport sys as _sys455\nfrom power_agent.skills_mainline_round455 import install as _install455\n_install455(_sys455.modules[__name__])\n';p.write_text(s)
        p=source/'gateway_source/scripts/research_sampling_gateway_round326.py';s=p.read_text();old="names = {name:i+1 for i, name in enumerate(JOB['tasks'])}"
        if old in s:s=s.replace(old,'names = '+repr({name:i+1 for i,name in enumerate(canonical)}))
        else:
            lines=s.splitlines();lines=[('names = '+repr({name:i+1 for i,name in enumerate(canonical)})) if line.startswith('names = ') else line for line in lines];s='\n'.join(lines)+'\n'
        p.write_text(s)
        for index,policy in enumerate(POLICIES):
            for phase,tasks in [('pilot',pilot),('confirmation',confirmation),('full',full)]:
                folder=target/policy/phase
                if model=='qwen3.5':
                    folder.mkdir(parents=True,exist_ok=True)
                    for kind in ['gateway_source','terminal_source']:
                        (folder/kind).symlink_to(source/kind)
                    for name in ['assets','inventory.json','environment_overrides_round390','skills_template.json']:
                        (folder/name).symlink_to(original/name)
                    plan=copy.deepcopy(common);plan['tasks']['skillsbench']=tasks;plan.update(method=policy,controls=[])
                    write(folder/'plan.json',plan)
                    result=folder/'jobs'/f'skillsbench_{policy}_s{seed}'
                    endpoint=reg['endpoints']['qwen35'][[3,5,6,7][index]]
                    command=[PY,'-u',str(ROOT/'scripts/run_skills_tuning_round416.py'),'--campaign',str(folder),
                        '--policy',policy,'--seed',str(seed),'--endpoint',endpoint,'--gateway-port',str(30200+index*4+['pilot','confirmation','full'].index(phase)),
                        '--concurrency','12','--profile-family','455'];env={}
                else:
                    result=folder
                    job=copy.deepcopy(base);job.update(id=f'skillsbench_{policy}_{phase}_s{seed}',policy=policy,tasks=tasks,
                        progress_profile=asdict(module.RECIPES[policy]),port=30300+index*4+['pilot','confirmation','full'].index(phase),
                        concurrency=8,sentry_playbook_path=str(folder/'unused_playbook.json'))
                    write(folder/'job.json',job)
                    command=[PY,'-u',str(ROOT/'scripts/queue_glm_benchmarks_round403.py'),'--job',str(folder/'job.json')]
                    env=dict(GLM403_GATEWAY_SOURCE=str(source/'gateway_source'))
                identifier=f'{model}_{policy}_{phase}'
                item=dict(id=identifier,model=model,kind='skills',folder=str(result),planned=len(tasks),command=command,env=env,
                    required=True,priority=0 if model=='qwen3.5' else 5,max_starts=2,
                    research_policy=policy,research_phase=phase,research_protocol=str(target/'protocol.json'))
                if model=='glm':item['dependencies']=[j['id'] for j in reg['jobs'] if j['model']=='glm' and j['kind']=='glm_claw']
                if phase!='pilot':item['research_gate']=str(target/policy/('pilot_gate.json' if phase=='confirmation' else 'confirmation_gate.json'))
                reg['jobs'].append(item)
    reg['skills455_registered']=True;write(RUN/'registration.json',reg)

if __name__=='__main__':prepare();print('Registered four mainline candidates per model, with pilot/confirmation/full gates.')
