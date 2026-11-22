"""Freeze a mechanism-constrained Skills search and its matched controls."""
import copy
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from power_agent.skills_mainline_scale_round461 import CONFIGS,STATIC
from scripts.queue_skills_tuning_round416 import read,write
RUN=ROOT/'artifacts/skills_mainline_scale_round461_20261101'
OLD=ROOT/'artifacts/paper_skills_round458_20261101'
CONTROLS=ROOT/'artifacts/skills_qualification_round460_20261101'
NODES=['147','168','164','141']
MODES=['no_error','no_loop','no_adaptive','temperature_only','presence_only']

def bridge(endpoint):
    port=int(endpoint.rsplit(':',1)[1]);return f'http://109.22.117.207:{31800+port-30800}'
def main():
    if (RUN/'registration.json').exists():return
    reg=read(OLD/'registration.json');extra=read(CONTROLS/'registration.json')['jobs'];jobs=[];candidates=list(CONFIGS)
    for tag,model in [('qwen35','Qwen/Qwen3.5-35B-A3B'),('qwen36','Qwen/Qwen3.6-35B-A3B')]:
        source=RUN/tag/'source/gateway_source'
        shutil.copytree(OLD/tag/'source/gateway_source',source,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.log'))
        # Process ownership/transport changes only; sampling sources stay frozen.
        for name in ['run_skillsbench_retry_round315.py','run_skillsbench_corrected_round312.py','run_skillsbench_official_round310.py','background_processes_round457.py']:
            text=(ROOT/'scripts'/name).read_text().replace('sys.path.insert(0,str(ROOT))','sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
            if tag=='qwen36':text=text.replace('Qwen3.5-35B-A3B','Qwen3.6-35B-A3B')
            (source/'scripts'/name).write_text(text)
        shutil.copyfile(ROOT/'power_agent/skills_mainline_scale_round461.py',source/'power_agent/skills_mainline_scale_round461.py')
        p=source/'power_agent/progress_sampling_round355.py';text=p.read_text()
        text+='\nfrom power_agent.skills_mainline_scale_round461 import CONFIGS as _configs461, add_ablations as _ablations461, install as _install461\nfor _candidate461 in list(_configs461): _ablations461(_candidate461)\n_install461(_module458.modules[__name__])\n';p.write_text(text)
        for phase in ['pilot','confirmation','full']:
            base=next(j for j in reg['jobs'] if j['id']==f'{tag}_main_skills404_{phase}')
            common=[j for j in reg['jobs'] if j.get('kind')=='skills' and j['id'].startswith(tag+'_') and j['phase']==phase and j.get('control')]
            common += [j for j in extra if j['tag']==tag and j['phase']==phase]
            if phase=='full':
                # The earlier control campaign registered pilot/confirmation;
                # allocate its unchanged policies on the final disjoint block.
                for earlier in [j for j in extra if j['tag']==tag and j['phase']=='pilot']:
                    item=copy.deepcopy(earlier);campaign=RUN/tag/'common_full'/item['policy'];campaign.mkdir(parents=True,exist_ok=True)
                    for name in ['gateway_source','terminal_source','assets','inventory.json','environment_overrides_round390','skills_template.json']:
                        (campaign/name).symlink_to(Path(earlier['campaign'])/name)
                    plan=read(Path(base['campaign'])/'plan.json');plan['method']=item['policy'];write(campaign/'plan.json',plan)
                    item.update(phase='full',tasks=base['tasks'],planned=base['planned'],campaign=str(campaign),folder=str(campaign/'jobs'/f"skillsbench_{item['policy']}_s333"),port=33000+len(jobs));common.append(item)
            for item in common:
                j=copy.deepcopy(item);j.update(id=f"{tag}_common_{j['policy']}_{phase}461",tag=tag,role='common',phase=phase,endpoint=bridge(j['endpoint']),node=NODES[len(jobs)%4])
                if phase=='full':j['port']=35000+len(jobs)
                p=RUN/'job_specs'/(j['id']+'.json');j['spec']=str(p);write(p,j);jobs.append(j)
            for policy in candidates+list(STATIC):
                owner=policy if policy in candidates else None
                variants=[policy]+([policy+'_'+m for m in MODES] if owner else [])
                for variant in variants:
                    campaign=RUN/tag/variant/phase;campaign.mkdir(parents=True,exist_ok=True)
                    (campaign/'gateway_source').symlink_to(source)
                    for name in ['terminal_source','assets','inventory.json','environment_overrides_round390','skills_template.json']:
                        (campaign/name).symlink_to(Path(base['campaign'])/name)
                    plan=read(Path(base['campaign'])/'plan.json');plan['method']=variant;write(campaign/'plan.json',plan)
                    lanes=[l for l in read(OLD/'allocation.json')['lanes'] if l['lane']==('skills' if tag=='qwen35' else 'skills36')]
                    lane=lanes[((candidates+list(STATIC)).index(policy)+variants.index(variant))%len(lanes)]
                    j=dict(id=f'{tag}_{variant}_{phase}461',kind='skills',tag=tag,model=model,policy=variant,seed=333,phase=phase,
                        campaign=str(campaign),folder=str(campaign/'jobs'/f'skillsbench_{variant}_s333'),tasks=base['tasks'],planned=base['planned'],
                        endpoint=bridge(lane['endpoint']),host=lane['host'],port=33000+len(jobs),control=variant not in candidates,
                        role='candidate' if variant in candidates else 'matched_ablation' if owner else 'common',owner=owner,
                        node=NODES[((candidates+list(STATIC)).index(policy)+(1 if tag=='qwen36' else 0))%4])
                    p=RUN/'job_specs'/(j['id']+'.json');j['spec']=str(p);write(p,j);jobs.append(j)
    write(RUN/'registration.json',dict(at=time.time(),jobs=jobs,candidates=candidates,nodes=NODES,admission_deadline=time.time()+48*3600))
    write(RUN/'protocol.json',dict(at=time.time(),unit='One official interactive trajectory per task and seed; first valid result including zero.',
        story='Stable ordinary decoding; public syntax/runtime failure or repeated nonprogress triggers typed bounded recovery. Logical failure/stall widens thought sampling while preserving action stability. Adaptive pressure decays with clean progress.',
        forbidden_for_selection='Actor never receives verifier reward, hidden tests, or selected future trajectories. No extra tools, prompts, judge or best-of retries.',
        grid=dict(anchors=['thought.6/action.4','thought.6/action.6','thought.8/action.8'],envelopes=['cautious','balanced','persistent'],repeat_thresholds=[2,3],candidates_per_model=18),
        selection='Exploratory24 tasks; at most two candidates per model may enter matched five-component ablations after beating every common control. Then disjoint24 confirmation and disjoint33 full block; require higher mean and no lower full-pass count against every common and matched ablation at each stage.',
        reuse='Reuse completed same-seed same-task common controls; run missing only. Candidate trajectories always fresh.',
        budget='Official per-task time, model and environment budgets unchanged; same sampler truncation as matched controls.',
        resources='Ten existing Qwen endpoints, 80 GPUs total. Four remote CPU coordinators. Skills requests use the existing globally capped six-request lanes. Existing paper baselines and GLM continue.',
        admission_hours=48))
    print('Candidate families',len(candidates),'registered jobs',len(jobs),'pilot candidate trajectories',18*24*2)
if __name__=='__main__':main()
