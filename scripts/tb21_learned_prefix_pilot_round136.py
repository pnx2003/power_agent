"""Fresh native/zero/learned single-path runs on six tasks absent from critic data."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_full80k_round84 import official_score_valid
from scripts.tb21_grounded_repair_round73 import write
from scripts.tb21_prefix_value_full_round128 import endpoint_ready

ART=ROOT/'artifacts';TAG='qwen35_learned_prefix_pilot_round136_20261016';ENDPOINT='http://109.22.128.147:18600/v1'
MANIFEST=ART/('tb21_manifest_'+TAG+'.json');QUEUE=ART/('tb21_queue_'+TAG+'.json');SOURCE=ART/('tb21_source_'+TAG)
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'

def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    head=ART/'dense_prefix_value_round135_20261016/value_all_training_tasks.json'
    learned=json.loads(head.read_text())
    old=json.loads((ART/'tb21_manifest_qwen35_prefix_native_baseline_round129_20261016.json').read_text())
    historical=set(json.loads((ART/'native_prefix_value_fidelity_round130_20261016/protocol.json').read_text())['tasks'])
    eligible=[]
    for row in sorted(old['rows'],key=lambda r:r['task']):
        cfg=json.loads(Path(row['configuration']).read_text())
        if row['task'] not in historical and cfg['agent']['kwargs']['sampling_budget_sec']<=900:eligible.append(row)
    chosen=eligible[:6];assert len(chosen)==6 and not set(r['task'] for r in chosen).intersection(learned['training_tasks'])
    original=json.loads((ART/'tb21_manifest_qwen35_prefix_value_full_round128_20261016.json').read_text())
    from harbor.models.trial.config import TrialConfig
    shutil.copytree(original['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    for file in ['power_agent/learned_prefix_value_round135.py','power_agent/compiled_prefix_value_round134.py','scripts/tb21_learned_prefix_pilot_round136.py']:
        shutil.copyfile(ROOT/file,SOURCE/file)
    instrument=SOURCE/'scripts/tb21_two_machine_round68.py'
    text=instrument.read_text().replace('    from power_agent.prefix_value_decoding_round127 import PrefixValueAgent as TB21LocalSamplingAgent','    import importlib')
    marker="    config = TrialConfig.model_validate_json(Path(row['configuration']).read_text())"
    text=text.replace(marker,marker+"\n    agent_module,agent_class=config.agent.import_path.split(':')\n    TB21LocalSamplingAgent=getattr(importlib.import_module(agent_module),agent_class)")
    instrument.write_text(text)
    shutil.copyfile(head,SOURCE/'learned_value_head.json');shutil.copyfile(ART/'compiled_value_processors_round134_20261016.json',SOURCE/'compiled_value_processors.json')
    configs=ART/('tb21_configs_'+TAG);configs.mkdir();rows=[]
    for base in chosen:
        for arm in ['learned_value','learned_zero','base80k','learned_value256']:
            cfg=json.loads(Path(base['configuration']).read_text());name=f"tb21-{arm}-{base['task']}-{TAG}"
            cfg.update(trial_name=name,trials_dir=str(ART/('tb21_trials_'+TAG)))
            cfg['agent'].update(concurrency_group=name)
            kw=cfg['agent']['kwargs'];kw.update(api_base=ENDPOINT,sampling_seed=2026106101,repair_index_path=str(SOURCE/'repair_memory.json'),experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            assert kw['llm_kwargs']['max_tokens']==80000 and not kw['llm_kwargs']['native_generated_token_query']
            if arm!='base80k':
                cfg['agent'].update(name='supervised-single-path-prefix-value',import_path='power_agent.learned_prefix_value_round135:LearnedPrefixValueAgent')
                kw['experiment_arm']=arm
                kw['llm_kwargs'].update(process_head_path=str(SOURCE/'learned_value_head.json'),process_target_task=base['task'],process_processor_path=str(SOURCE/'compiled_value_processors.json'),learned_stride=256 if arm=='learned_value256' else 64)
            TrialConfig.model_validate(cfg)
            path=configs/(name+'.json');write(path,cfg)
            rows.append(dict(name=name,task=base['task'],arm=arm,seed=2026106101,endpoint=ENDPOINT,pool='validation' if arm in ('learned_value','learned_value256') else 'full',stage='heldout_critic_pilot6',configuration=str(path),outcome=str(Path(cfg['trials_dir'])/name/'outcome.json'),phase='registered'))
    manifest=dict(registered_at=datetime.now(timezone.utc).isoformat(),tasks=[r['task'] for r in chosen],rows=rows,source_snapshot=str(SOURCE),model='Qwen3.5-35B-A3B',head_source=str(head),
        selection='First six sorted tasks absent from original70 critic tasks with original agent budget<=900s. No selection by official task result or learned-head rank.',
        reply_cap=80000,original_resources_and_timeouts=True,student_weights_frozen=True,hidden_tests_used_online=False,
        method='Sparse top8/beta4 single-token guidance, learned head at stride64 with a stride256 ablation. One compiled critic token per candidate, fully charged. No alternate agent continuations.',
        control='Zero strength retains identical critic overhead; native is a fresh original unsegmented base80k run.',
        limits='Six inspected benchmark tasks outside critic training; exploratory pilot, not sufficient evidence of general improvement.',per_endpoint_actor_cap=8)
    write(MANIFEST,manifest);return manifest

def analyze():
    m=json.loads(MANIFEST.read_text());records=[]
    for row in m['rows']:
        path=Path(row['outcome']);o=json.loads(path.read_text()) if path.exists() else {}
        records.append(dict(task=row['task'],arm=row['arm'],phase=o.get('phase','pending'),reward=o.get('raw_reward'),official_valid=official_score_valid(o),cleanup=o.get('cleanup_complete',False),resources=o.get('actual_resources_verified',False),billing=o.get('output_charge_verified',False),physical_RPC=o.get('physical_RPC'),outcome=str(path)))
    pairs={}
    for control in ['learned_zero','base80k','learned_value256']:
        matches=[]
        for task in m['tasks']:
            arms={r['arm']:r for r in records if r['task']==task and r['official_valid']}
            if 'learned_value' in arms and control in arms:matches.append((arms['learned_value']['reward'],arms[control]['reward']))
        pairs[control]=dict(pairs=len(matches),wins=sum(a>b for a,b in matches),losses=sum(a<b for a,b in matches),left_successes=sum(a==1 for a,b in matches),right_successes=sum(b==1 for a,b in matches))
    result=dict(at=datetime.now(timezone.utc).isoformat(),planned=len(records),valid=sum(r['official_valid'] for r in records),complete=all(r['official_valid'] and r['cleanup'] and r['resources'] for r in records),comparisons=pairs,records=records)
    write(ART/('tb21_analysis_'+TAG+'.json'),result);return result

def schedule(resume=False):
    m=prepare()
    if QUEUE.exists():
        q=json.loads(QUEUE.read_text());assert resume and not process_live(q['pid'])
    else:q=dict(rows=m['rows'])
    q.update(pid=__import__('os').getpid(),phase='waiting_patched_service')
    while True:
        activation=json.loads((ART/'remote147_patch_activation_round134_20261016.json').read_text())
        if not activation.get('runtime_patch_loaded') or not endpoint_ready(ENDPOINT):write(QUEUE,q);time.sleep(15);continue
        for row in q['rows']:
            if row['phase']=='driver_started' and not process_live(row['pid']):row['phase']='driver_terminal'
        active=Counter(r['arm'] for r in q['rows'] if r['phase']=='driver_started')
        dense=json.loads((ART/'dense_prefix_value_round135_20261016/state.json').read_text());auxiliary=dense['phase'] in ('waiting_patched_service','waiting_shared_slot','collecting_fixed_features')
        for row in q['rows']:
            cap=1 if row['arm']=='learned_value256' and auxiliary else 2
            if row['phase']!='registered' or active[row['arm']]>=cap:continue
            with (ROOT/'logs'/(row['name']+'.log')).open('x') as stream:
                child=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row.update(phase='driver_started',pid=child.pid);active[row['arm']]+=1
        q['phase']='running';write(QUEUE,q);analyze()
        if all(r['phase']=='driver_terminal' for r in q['rows']):
            q.update(phase='terminal');write(QUEUE,q)
            paused_path=ART/'prefix_value_paused_endpoints_round129_20261016.json';paused=json.loads(paused_path.read_text());paused.pop(ENDPOINT,None);write(paused_path,paused)
            return
        time.sleep(15)

async def trial(name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE,driver.MANIFEST=SOURCE,MANIFEST
    await driver.trial(name)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--schedule',action='store_true');parser.add_argument('--resume',action='store_true');parser.add_argument('--analyze',action='store_true');parser.add_argument('--trial');args=parser.parse_args()
    if args.prepare:print(json.dumps(dict(trials=len(prepare()['rows']))))
    elif args.schedule or args.resume:schedule(args.resume)
    elif args.analyze:print(json.dumps(analyze(),indent=2))
    elif args.trial:asyncio.run(trial(args.trial))
