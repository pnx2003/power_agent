"""Explicit infrastructure refills; retain pure round90 and every failed cost."""
import argparse
import asyncio
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts'
PREVIOUS='qwen35_two_methods_seven_hosts_round285_20261018'
TAG='qwen35_missing_scores_refill_round289_20261018'
SOURCE=ART/('tb21_source_'+TAG);DEST=ART/TAG
MANIFEST=ART/f'tb21_manifest_{TAG}.json'
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
ENDPOINTS=[f'http://109.22.128.{n}:18600/v1' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610/v1']
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']


def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)


def prepare():
    assert not MANIFEST.exists(),'Do not repeat registered refills'
    old=read(ART/f'tb21_manifest_{PREVIOUS}.json');native=read(ART/'tb21_full80k_manifest_qwen35_round90_20261014.json')
    analysis=read(ART/f'tb21_analysis_{PREVIOUS}.json');reference=read(ART/PREVIOUS/'round90_native_reference.json')
    candidates=[]
    for row in reference['records']:
        if not row['valid']:
            original=next(r for r in native['rows'] if r['task']==row['task'] and r['arm']=='base80k' and r['stage']!='qualification')
            candidates.append((dict(original,arm='native_stats'),native['source_snapshot'],row))
    for record in analysis['records']:
        if record['arm'] not in ['length_thought_native','native_screen_feedback_recipe'] or record['valid'] or record['phase']!='terminal':continue
        original=next(r for r in old['rows'] if r['task']==record['task'] and r['arm']==record['arm'])
        candidates.append((original,original.get('source_snapshot',old['source_snapshot']),record))
    from harbor.models.trial.config import TrialConfig
    rows=[];origins={}
    SOURCE.mkdir(parents=True);DEST.mkdir(parents=True)
    shutil.copyfile(__file__,SOURCE/Path(__file__).name)
    for index,(previous,source,record) in enumerate(candidates):
        source=Path(source)
        if str(source) not in origins:
            target=SOURCE/'origins'/source.name;shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copyfile(ROOT/'scripts/infra_support_round289.py',target/'scripts/infra_support_round289.py')
            shutil.copyfile(Path(old['source_snapshot'])/'scripts/tb21_two_machine_round68.py',target/'scripts/infra_driver_round289.py')
            if not (target/'power_agent/execution_archive_environment_round126.py').exists():
                shutil.copyfile(Path(old['source_snapshot'])/'power_agent/execution_archive_environment_round126.py',target/'power_agent/execution_archive_environment_round126.py')
            origins[str(source)]=target
        target=origins[str(source)];c=read(previous['configuration']);name=f'tb21-{previous["arm"]}-{previous["task"]}-{TAG}'
        c.update(trial_name=name,trials_dir=str(ART/f'tb21_trials_{TAG}'))
        c['agent']['concurrency_group']=name;c['agent']['kwargs'].update(api_base=ENDPOINTS[index%len(ENDPOINTS)],
            repair_index_path=str(target/'repair_memory.json'),experience_index_path=str(target/'compiled_training_experience.json'))
        # Preserve the original policy, model, sampling parameters, task limits and seed.
        env=next(r for r in old['rows'] if r['task']==previous['task'])
        transport=read(env['configuration'])['environment']
        c['environment']=transport
        c['environment']['import_path']='scripts.infra_support_round289:RefillEnvironment'
        c['environment']['kwargs']['infrastructure_task']=previous['task']
        assert c['agent']['kwargs']['llm_kwargs']['max_tokens']==80000
        TrialConfig.model_validate(c)
        cfg=ART/f'tb21_configs_{TAG}'/(name+'.json');write(cfg,c)
        error=record.get('exception');kind=error.get('exception_type') if isinstance(error,dict) else error
        rows.append(dict(name=name,arm=previous['arm'],task=previous['task'],seed=previous['seed'],endpoint=ENDPOINTS[index%len(ENDPOINTS)],
            pool='infrastructure-refill',configuration=str(cfg),outcome=str(Path(c['trials_dir'])/name/'outcome.json'),
            policy_source=str(target),original_policy_source=str(source),original_outcome=previous['outcome'],
            reason=kind,original_configuration=previous['configuration'],old_valid=False))
    write(MANIFEST,dict(at=now(),rows=rows,source_snapshot=str(SOURCE),tag=TAG,
        pure_round90_reference=str(ART/PREVIOUS/'round90_native_reference.json'),original_method_manifest=str(ART/f'tb21_manifest_{PREVIOUS}.json'),
        selection='Every terminal ungraded original native/method attempt; no scored failures retried, one registered refill per missing cell.',
        pending_original_trials_not_restarted=True,original_scores_not_overwritten=True,original16_included_in_original_method_denominator=True,
        supplemental_baseline_label='Original round90 plus explicitly labeled infrastructure refills; never relabeled as pure round90.',
        policy_source_byte_copies=True,model_and_sampling_unchanged=True,original_agent_and_verifier_test_timeouts_unchanged=True,
        repairs=['Retain verifier logs in finally even when grading times out.',
            'Prepare exact original verifier dependencies after the agent and outside test timeout; no tests or answers sent to actor.',
            'Use already injected exact uv 0.9.5 instead of downloading the same installer again; assertions and package pins unchanged.',
            'Retry only blank failed read-only tmux inspections twice.',
            'Return invalid Unicode as a visible tool error without executing or editing malformed command.'],
        cost_policy='Sum all original and refill physical model usage. Refills never erase spent original tokens; exact-accounting subset separate.',
        unknowns_not_zero=True))
    print('Registered',len(rows),'missing-score infrastructure refills')


async def trial(name):
    m=read(MANIFEST);row=next(r for r in m['rows'] if r['name']==name);source=Path(row['policy_source'])
    sys.path[:0]=[str(source),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from scripts.infra_support_round289 import install_unicode_rejection
    install_unicode_rejection()
    # Recorded-only publication optimization does not change sampling or tool actions.
    try:
        from power_agent.publication_trace_round186 import install_final_only_publication_dump
        install_final_only_publication_dump()
    except ModuleNotFoundError:pass
    spec=importlib.util.spec_from_file_location('infra_driver289',source/'scripts/infra_driver_round289.py')
    driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    driver.SOURCE=source;driver.MANIFEST=MANIFEST
    await driver.trial(name)


def analyze():
    from scripts import validate_two_sampling_methods_round285 as helper
    from scripts.tb21_full80k_round84 import official_score_valid
    m=read(MANIFEST);original=read(ART/f'tb21_analysis_{PREVIOUS}.json')
    native=read(m['pure_round90_reference'])['records']
    base=[dict(r,arm='native_stats') for r in native]+[r for r in original['records'] if r['arm'] in ['length_thought_native','native_screen_feedback_recipe']]
    lookup={(r['arm'],r['task']):dict(r) for r in base};refills=[]
    for row in m['rows']:
        summary=helper.outcome_summary(row['outcome']);refills.append(dict(row,**summary))
        if summary['phase']!='terminal':continue
        old=lookup[row['arm'],row['task']];new=dict(old)
        if summary['valid']:new.update(**summary,outcome=row['outcome'],refilled=True,original_outcome=row['original_outcome'])
        o=old.get('physical_RPC') or {};n=summary.get('physical_RPC') or {}
        new['physical_RPC']={k:o.get(k,0)+n.get(k,0) for k in ['requests','responses','valid_output_responses','known_input_tokens','known_output_tokens']}
        new['billing']=bool(old.get('billing') and summary.get('billing'))
        new['seconds']=None  # separately retain timing instead of mixing missing elapsed fields
        lookup[row['arm'],row['task']]=new
    records=list(lookup.values());groups={};right={r['task']:r for r in records if r['arm']=='native_stats' and r['valid']}
    for arm in ['native_stats','length_thought_native','native_screen_feedback_recipe']:
        selected=[r for r in records if r['arm']==arm];pairs=[(r,right[r['task']]) for r in selected if r['valid'] and r['task'] in right]
        groups[arm]=dict(planned=89,valid=sum(r['valid'] for r in selected),successes=sum(r['valid'] and r['reward']==1 for r in selected),
            paired_tasks=len(pairs),candidate_successes=sum(a['reward']==1 for a,b in pairs),native_successes=sum(b['reward']==1 for a,b in pairs),
            missing=[dict(task=r['task'],phase=r['phase'],exception=r.get('exception')) for r in selected if not r['valid']])
        if arm!='native_stats':groups[arm]['costs']=helper.cost_comparison(records,arm,'native_stats')
    report=dict(at=now(),refill_planned=len(refills),refill_terminal=sum(r['phase']=='terminal' for r in refills),refills=refills,
        arms=groups,records=records,scope='Original round90 plus labeled infrastructure refills; old16 retained, all original attempts retained in cost totals.',
        pure_round90_unchanged=True,unknowns_not_zero=True)
    write(ART/f'tb21_analysis_{TAG}.json',report);return report


def schedule():
    from scripts.validate_two_sampling_methods_round285 import server_info
    m=read(MANIFEST);ready=[server_info(e) for e in ENDPOINTS];write(DEST/'endpoints.json',ready)
    assert all(x['compatible'] for x in ready)
    children=[]
    for row in m['rows']:
        assert not Path(row['outcome']).parent.exists(),'Do not repeat attempted refills'
        with (DEST/(row['name']+'.log')).open('ab') as log:
            child=subprocess.Popen([PYTHON,str(SOURCE/Path(__file__).name),'--trial',row['name']],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        children.append((row,child))
    while True:
        write(DEST/'queue.json',dict(at=now(),pid=__import__('os').getpid(),rows=[dict(r,pid=p.pid,exit_code=p.poll()) for r,p in children]))
        analyze()
        if all(p.poll() is not None for r,p in children):break
        time.sleep(30)
    write(DEST/'terminal.json',dict(at=now(),exit_codes=[p.returncode for r,p in children]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--schedule',action='store_true');p.add_argument('--analyze',action='store_true');p.add_argument('--trial');a=p.parse_args()
    if a.prepare:prepare()
    elif a.schedule:schedule()
    elif a.analyze:print(json.dumps({k:v for k,v in analyze().items() if k not in ['records','refills','arms']}))
    elif a.trial:asyncio.run(trial(a.trial))
