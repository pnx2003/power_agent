"""Fresh local pilot of full-support, bounded context-contrast decoding."""
import argparse
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write

ART=ROOT/'artifacts';TAG='qwen35_context_contrast_pilot_round146_20261016';API='http://127.0.0.1:18610/v1'
MANIFEST=ART/('tb21_manifest_'+TAG+'.json');QUEUE=ART/('tb21_queue_'+TAG+'.json');SOURCE=ART/('tb21_source_'+TAG)
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'

def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    from harbor.models.trial.config import TrialConfig
    original=json.loads((ART/'tb21_manifest_qwen35_prefix_native_baseline_round129_20261016.json').read_text())
    eligible=[]
    for row in sorted(original['rows'],key=lambda r:r['task']):
        cfg=json.loads(Path(row['configuration']).read_text())
        if cfg['agent']['kwargs']['sampling_budget_sec']<=900:eligible.append(row)
    chosen=eligible[:6]
    frozen=json.loads((ART/'tb21_manifest_qwen35_prefix_value_full_round128_20261016.json').read_text())
    shutil.copytree(frozen['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    for file in ['power_agent/full_support_value_math_round138.py','power_agent/full_support_prefix_value_round138.py','power_agent/biased_anchor_features_round141.py','power_agent/context_contrast_round145.py','power_agent/context_contrast_agent_round146.py','scripts/tb21_context_contrast_pilot_round146.py']:
        shutil.copyfile(ROOT/file,SOURCE/file)
    instrument=SOURCE/'scripts/tb21_two_machine_round68.py'
    text=instrument.read_text().replace('    from power_agent.prefix_value_decoding_round127 import PrefixValueAgent as TB21LocalSamplingAgent',
        '    import importlib')
    marker="    config = TrialConfig.model_validate_json(Path(row['configuration']).read_text())"
    text=text.replace(marker,marker+"\n    agent_module,agent_class=config.agent.import_path.split(':')\n    TB21LocalSamplingAgent=getattr(importlib.import_module(agent_module),agent_class)")
    instrument.write_text(text)
    directory=ART/('tb21_configs_'+TAG);directory.mkdir();rows=[]
    for old in chosen:
        for arm in ['contrast_value','contrast_zero','base80k']:
            cfg=json.loads(Path(old['configuration']).read_text());name=f"tb21-{arm}-{old['task']}-{TAG}"
            cfg.update(trial_name=name,trials_dir=str(ART/('tb21_trials_'+TAG)))
            cfg['agent']['concurrency_group']=name
            kw=cfg['agent']['kwargs'];kw.update(api_base=API,experiment_arm=arm,sampling_seed=2026106101,
                repair_index_path=str(SOURCE/'repair_memory.json'),experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            if arm!='base80k':
                cfg['agent'].update(name='full-support-single-path-value',import_path='power_agent.context_contrast_agent_round146:ContextContrastAgent')
                kw['llm_kwargs'].update(full_support_stride=64,value_update_kind='exponential')
            assert kw['llm_kwargs']['max_tokens']==80000 and not kw['llm_kwargs']['native_generated_token_query']
            TrialConfig.model_validate(cfg);path=directory/(name+'.json');write(path,cfg)
            rows.append(dict(name=name,task=old['task'],arm=arm,seed=2026106101,endpoint=API,pool='validation',stage='context_contrast_pilot6',
                configuration=str(path),outcome=str(Path(cfg['trials_dir'])/name/'outcome.json'),archive_ready_file=old.get('archive_ready_file'),phase='registered'))
    record=dict(registered_at=datetime.now(timezone.utc).isoformat(),rows=rows,tasks=[r['task'] for r in chosen],source_snapshot=str(SOURCE),
        method='Full-support exponential update from clipped[-2,2] full/short-context log density contrast, strength1, stride64,top8. One short-view scoring token per decision; no alternate agent tails.',
        model='Qwen3.5-35B-A3B',seed=2026106101,reply_cap=80000,original_resources_and_timeouts=True,max_new_actors=3,
        task_selection='First six alphabetical tasks in original89 with original agent budget<=900s; no outcome/score-based selection.',
        controls='Fresh mass_zero retains identical score calls, top-k logprob transport and segmentation. Fresh native retains original unsegmented80k generation.',
        qualification='Existing full-support coupling and ordinary bias transport verified on live local model. Fixed3053-site context-contrast offline screen is inconclusive at strong intervention because ESS is low; no positive efficacy certificate assumed.',
        scope='Eighteen exploratory runs on previously inspected benchmark tasks. Exact density objective and full-support transport do not imply true task improvement; this pilot measures it. Original267 unchanged.')
    write(MANIFEST,record);return record

def analyze():
    m=json.loads(MANIFEST.read_text());records=[]
    for row in m['rows']:
        path=Path(row['outcome']);o=json.loads(path.read_text()) if path.exists() else {}
        decisions=path.parent/'agent/full_support_value_steps.jsonl'
        steps=[json.loads(l) for l in decisions.read_text().splitlines()] if decisions.exists() else []
        records.append(dict(task=row['task'],arm=row['arm'],outcome=str(path),phase=o.get('phase','pending'),reward=o.get('raw_reward'),official_valid=official_score_valid(o),
            cleanup=o.get('cleanup_complete',False),resources=o.get('actual_resources_verified',False),billing=o.get('output_charge_verified',False),
            physical_RPC=o.get('physical_RPC'),actor_output_charge=o.get('output_charge'),
            input_usage_unrecorded=row['name'] in m.get('billing_instrumentation_amendment',{}).get('affected_started_trials',[]),
            guidance_sites=len(steps),changed_native_tokens=sum(s['changed_native_proposal'] for s in steps)))
    pairs={}
    for control in ['contrast_zero','base80k']:
        paired=[]
        for task in m['tasks']:
            by={r['arm']:r for r in records if r['task']==task and r['official_valid']}
            if 'contrast_value' in by and control in by:paired.append((by['contrast_value']['reward'],by[control]['reward']))
        pairs[control]=dict(pairs=len(paired),wins=sum(a>b for a,b in paired),losses=sum(a<b for a,b in paired))
    result=dict(at=datetime.now(timezone.utc).isoformat(),planned=18,valid=sum(r['official_valid'] for r in records),
        complete=all(r['official_valid'] and r['resources'] and r['cleanup'] for r in records),
        complete_cost_accounting=all(r['billing'] and not r['input_usage_unrecorded'] for r in records),comparisons=pairs,records=records)
    write(ART/('tb21_analysis_'+TAG+'.json'),result);return result

def schedule(resume=False):
    m=prepare()
    if QUEUE.exists():
        q=json.loads(QUEUE.read_text());assert resume and not process_live(q['pid'])
    else:q=dict(rows=m['rows'])
    q.update(pid=os.getpid(),phase='running_registered_pilot')
    while True:
        for row in q['rows']:
            if row['phase']=='driver_started' and not process_live(row['pid']):row['phase']='driver_terminal'
        active=sum(r['phase']=='driver_started' for r in q['rows'])
        for row in q['rows']:
            if active>=3:break
            if row['phase']!='registered':continue
            if row.get('archive_ready_file') and not Path(row['archive_ready_file']).exists():continue
            with (ROOT/'logs'/(row['name']+'.log')).open('x') as stream:
                child=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row.update(phase='driver_started',pid=child.pid);active+=1
        q['at']=datetime.now(timezone.utc).isoformat();write(QUEUE,q);analyze()
        if all(r['phase']=='driver_terminal' for r in q['rows']):q['phase']='terminal';write(QUEUE,q);return
        time.sleep(15)

async def trial(name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE,driver.MANIFEST=SOURCE,MANIFEST
    await driver.trial(name)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--schedule',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--analyze',action='store_true');p.add_argument('--trial');a=p.parse_args()
    if a.prepare:print(json.dumps(dict(trials=len(prepare()['rows']))))
    elif a.schedule or a.resume:schedule(a.resume)
    elif a.analyze:print(json.dumps(analyze(),indent=2))
    elif a.trial:asyncio.run(trial(a.trial))
