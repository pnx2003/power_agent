"""Fresh corrected paper baselines and canonical-seed Skills research blocks."""
import copy
import json
from pathlib import Path
import random
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write
from power_agent.skills_recovery_round458 import POLICIES
RUN=ROOT/'artifacts/paper_skills_round458_20261101'


def copy_source(source,target):
    if target.exists():return
    shutil.copytree(source,target,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.log'))


def main():
    if (RUN/'registration.json').exists():return
    allocation=read(RUN/'allocation.json');lanes=allocation['lanes']
    original=ROOT/'artifacts/main_method_research_round445_20261031'
    config=read(original/'registration.json')['skills'];canonical=config['canonical_tasks']
    # Fixed canonical task IDs determine every native seed, even for subsets.
    shuffled=list(canonical);random.Random(458).shuffle(shuffled)
    split=dict(pilot=shuffled[:24],confirmation=shuffled[24:48],full=shuffled[48:])
    jobs=[]
    for model,tag,lane_name in [('Qwen/Qwen3.5-35B-A3B','qwen35','skills'),('Qwen/Qwen3.6-35B-A3B','qwen36','skills36')]:
        source=RUN/tag/'source'
        for kind in ['gateway_source','terminal_source']:
            copy_source(original/'source'/kind,source/kind)
            for name in ['skills_recovery_round458.py','main_experiment_components_round404.py']:
                shutil.copy2(ROOT/'power_agent'/name,source/kind/'power_agent'/name)
            p=source/kind/'power_agent/progress_sampling_round355.py'
            text=(ROOT/'power_agent/progress_sampling_round355.py').read_text()
            text+='\nimport sys as _module458\nfrom power_agent.skills_recovery_round458 import install as _install458\n_install458(_module458.modules[__name__])\n'
            p.write_text(text)
            if tag=='qwen36':
                for package in ['scripts','power_agent']:
                    for p in (source/kind/package).glob('*.py'):
                        text=p.read_text();text=text.replace('Qwen3.5-35B-A3B','Qwen3.6-35B-A3B');p.write_text(text)
            # Disable stale cross-campaign priority gates in this new source.
            (source/kind/'power_agent/experiment_priority_round376.py').write_text('def defer(*a,**k): return False\ndef primary_pending(): return False\n')
        p=source/'gateway_source/scripts/research_sampling_gateway_round326.py';text=p.read_text()
        lines=text.splitlines();lines=[('names = '+repr({name:i+1 for i,name in enumerate(canonical)})) if line.startswith('names = ') else line for line in lines];p.write_text('\n'.join(lines)+'\n')
        choices=[l for l in lanes if l['lane']==lane_name]
        for i,policy in enumerate(POLICIES):
            for phase,tasks in split.items():
                campaign=RUN/tag/policy/phase;campaign.mkdir(parents=True,exist_ok=True)
                for name in ['gateway_source','terminal_source']:
                    p=campaign/name
                    if not p.exists():p.symlink_to(source/name)
                reference=ROOT/'artifacts/eight_node_round428_20261030/skills_adaptation'
                for name in ['assets','inventory.json','environment_overrides_round390','skills_template.json']:
                    p=campaign/name
                    if not p.exists():p.symlink_to(reference/name)
                plan=copy.deepcopy(read(reference/'plan.json'));plan.update(model=model,model_path='/cpfs01/models/'+model,method=policy,controls=[],default_seed=333)
                plan['tasks']['skillsbench']=tasks;write(campaign/'plan.json',plan)
                folder=campaign/'jobs'/f'skillsbench_{policy}_s333';lane=choices[i%len(choices)]
                item=dict(id=f'{tag}_{policy}_{phase}',kind='skills',model=model,policy=policy,seed=333,
                    phase=phase,campaign=str(campaign),folder=str(folder),tasks=tasks,planned=len(tasks),
                    endpoint=lane['endpoint'],host=lane['host'],port=31000+len(jobs),
                    required_gate=None if phase=='pilot' else str(RUN/tag/policy/(phase+'_gate.json')),
                    control=policy not in list(POLICIES[:4]),max_starts=2)
                path=RUN/'job_specs'/f"{item['id']}.json";write(path,item);item['spec']=str(path);jobs.append(item)
    # The corrected paper arms never import the old erroneous scores.
    source=RUN/'baseline/terminal_source'
    copy_source(ROOT/'artifacts/paper_baselines_round402_20261027/terminal_source',source)
    for name in ['sentry_chat_round400.py','sentry_paper_round400.py','paper_history_round455.py','paper_io_round458.py',
        'sentinel_author_round401.py','gwa_author_round401.py','tb21_gwa_author_round401.py','tb21_sentry_paper_round400.py',
        'tb21_paper_baselines_round401.py','tb21_cache_transport_round448.py','tb21_cached_image_round396.py']:
        shutil.copy2(ROOT/'power_agent'/name,source/'power_agent'/name)
    baseplan=read(ROOT/'artifacts/paper_baselines_round402_20261027/plan.json')
    templates={}
    for job in baseplan['jobs']:
        if job['policy'] in ['sentry_author','sentinel_author','gwa_author']:
            templates.setdefault((job['benchmark'],job['policy']),job)
    baseline_lanes=[l for l in lanes if l['lane']=='baseline']
    for (benchmark,policy),template in templates.items():
        tasks=template['tasks']
        for stream in range(2 if policy=='sentry_author' else 1):
            job=copy.deepcopy(template);identifier=f'{benchmark}_{policy}'+(f'_stream{stream}' if policy=='sentry_author' else '')
            folder=RUN/'baseline/jobs'/identifier
            job.update(id=identifier,tasks=tasks[stream::2] if policy=='sentry_author' else tasks,
                endpoint=baseline_lanes[(len(jobs)+stream)%8]['endpoint'],endpoints=[l['endpoint'] for l in baseline_lanes],
                source_snapshot=str(source),port=31200+len(jobs),concurrency=1 if policy=='sentry_author' else 12,
                environment_preparation_limit=1 if policy=='sentry_author' else 18,
                sentry_playbook_path=str(folder/'playbook.json'),embedding_url='http://127.0.0.1:19851/v1',
                gateway_script=str(ROOT/'scripts/paper_baseline_gateway_round401.py'),
                resume_infrastructure_round407=True,cache_transport_round448=True)
            if policy=='sentry_author':job['endpoints']=[job['endpoint']]
            path=folder/'job.json';write(path,job)
            jobs.append(dict(id=identifier,kind='baseline',model='Qwen/Qwen3.5-35B-A3B',policy=policy,
                benchmark=benchmark,phase='full',folder=str(folder),spec=str(path),planned=len(job['tasks']),
                validation_gate=str(RUN/'baseline/validation'/f'{policy}.json'),max_starts=2))
    baseline=RUN/'baseline';baseline.mkdir(exist_ok=True)
    for name in ['assets','skills_template.json']:
        p=baseline/name
        if not p.exists():p.symlink_to(ROOT/'artifacts/progress_confirmation_round375_20261025'/name)
    write(RUN/'protocol.json',dict(at=time.time(),tasks=canonical,splits=split,seed=333,
        selection='Freeze candidate on24 development tasks, verify on disjoint24 before33 remaining; fresh controls and all first-valid zeros retained.',
        mechanisms='Public errors and consecutive nonprogress; adaptive pressure; distinct thought/action sampling; precision repair and loop exploration.',
        baseline='Fresh corrected implementations; no erroneous historical score reuse; Sentry two ordered streams per benchmark; frozen independent Sentinel calibration retained.',
        resource='Eight Qwen3.5 endpoints, baseline6+skills6 physical requests each; two Qwen3.6 endpoints skills6 each.'))
    write(RUN/'registration.json',dict(at=time.time(),jobs=jobs,admission_deadline=time.time()+24*3600))
    print('Registered',len(jobs),'jobs; Skills',len([j for j in jobs if j['kind']=='skills']),'baseline',len([j for j in jobs if j['kind']=='baseline']))


if __name__=='__main__':main()
