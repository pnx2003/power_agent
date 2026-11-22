"""Combine the two promising policies; original16 plus complementary/guard tasks."""
import argparse
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts'
TAG='hybrid_sampling_round295_20261018'
SOURCE=ART/('tb21_source_'+TAG);MANIFEST=ART/('tb21_manifest_'+TAG+'.json');DEST=ART/TAG
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
PREVIOUS='qwen35_two_methods_seven_hosts_round285_20261018'
ARMS=['hybrid_full15','hybrid_thought15','hybrid_thought05']
TASKS=['code-from-image','extract-elf','fix-git','git-multibranch','mailman','model-extraction-relu-logits','modernize-scientific-stack','multi-source-data-merger','nginx-request-logging','path-tracing','portfolio-optimization','pypi-server','pytorch-model-recovery','query-optimize','regex-chess','sqlite-db-truncate','custom-memory-heap-crash','merge-diff-arc-agi-task','sqlite-with-gcov','cancel-async-tasks','distribution-search','tune-mjcf','filter-js-from-html','password-recovery']
ENDPOINTS=[f'http://109.22.128.{n}:18600/v1' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610/v1']
sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']


def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)


def prepare():
    assert not MANIFEST.exists(),'Preserve registered experiment; do not repeat.'
    old=read(ART/f'tb21_manifest_{PREVIOUS}.json')
    shutil.copytree(old['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(ROOT/'power_agent/extended_error_recovery_round288.py',SOURCE/'power_agent/extended_error_recovery_round288.py')
    shutil.copyfile(ROOT/'power_agent/hybrid_length_feedback_round295.py',SOURCE/'power_agent/hybrid_length_feedback_round295.py')
    shutil.copyfile(ROOT/'scripts/infra_support_round289.py',SOURCE/'scripts/infra_support_round289.py')
    shutil.copyfile(ROOT/'scripts/hybrid_environment_round295.py',SOURCE/'scripts/hybrid_environment_round295.py')
    shutil.copyfile(__file__,SOURCE/'scripts'/Path(__file__).name)
    DEST.mkdir(exist_ok=True);rows=[]
    from harbor.models.trial.config import TrialConfig
    for index,task in enumerate(TASKS):
        previous=next(r for r in old['rows'] if r['task']==task and r['arm']=='native_screen_feedback_recipe')
        for arm in ARMS:
            c=read(previous['configuration']);name=f'tb21-{arm}-{task}-{TAG}'
            c.update(trial_name=name,trials_dir=str(ART/f'tb21_trials_{TAG}'))
            c['agent'].update(name=arm,concurrency_group=name,import_path='power_agent.hybrid_length_feedback_round295:HybridLengthFeedbackAgent')
            c['agent']['kwargs'].update(experiment_arm=arm,api_base=ENDPOINTS[index%len(ENDPOINTS)],
                repair_index_path=str(SOURCE/'repair_memory.json'),experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            c['environment']['import_path']='scripts.hybrid_environment_round295:HybridExperimentEnvironment'
            c['environment']['kwargs']['infrastructure_task']=task
            assert c['agent']['kwargs']['llm_kwargs']['max_tokens']==80000
            TrialConfig.model_validate(c)
            path=ART/f'tb21_configs_{TAG}'/(name+'.json');write(path,c)
            public=SOURCE/'task_public_inputs'/task;public.mkdir(parents=True,exist_ok=True)
            for filename in ['instruction.md','task.toml']:shutil.copyfile(Path(c['task']['path'])/filename,public/filename)
            rows.append(dict(name=name,arm=arm,task=task,endpoint=ENDPOINTS[index%len(ENDPOINTS)],seed=previous['seed'],
                pool='trajectory-development',stage='original16' if index<16 else 'complement8',configuration=str(path),
                outcome=str(Path(c['trials_dir'])/name/'outcome.json'),previous_error_outcome=previous['outcome']))
    controls=read(ART/'tb21_analysis_qwen35_missing_scores_refill_round289_20261018.json')
    selected_controls=[r for r in controls['records'] if r['task'] in TASKS]
    assert len(selected_controls)==72 and all(r['valid'] for r in selected_controls)
    write(DEST/'control_reference.json',dict(at=now(),source_at=controls['at'],records=selected_controls,scope='Original round90 and explicitly labeled infrastructure refills, plus both old sampling policies. No new controls.'))
    write(MANIFEST,dict(at=now(),tag=TAG,rows=rows,tasks=TASKS,arms=ARMS,source_snapshot=str(SOURCE),
        development_selected_from_observed_failures=True,independent_holdout=False,new_baseline_runs=0,
        baseline_reference=str(DEST/'control_reference.json'),reply_cap=80000,
        original_task_resources_and_timeouts=True,default_sampling='Unchanged original long8192 policy',thinking_boundary=8192,original_error_detector=True,recovery_window=1,
        differences=dict(hybrid_full15='Long8192 by default, original recovery T1/p.95/k20/presence1.5 for the whole next reply after error.',hybrid_thought15='Same default and recovery thought distribution, Code actions after natural thought close.',hybrid_thought05='Same as thought15, only recovery thought presence penalty reduced to0.5.'),
        online_only_public_terminal_feedback=True,alternate_paths=0,critic_calls=0,prompt_changes=0,
        original16_policy='Original16 stay in original-method aggregate. New policies have no reused scores; old16 cannot be relabeled as new-policy outcomes.',
        scope='Exploratory combination/parameter study: original16 plus eight tasks selected for complementary gains and native-success regressions. Independent holdout=False. Original controls reused, no outcome-based reruns. All attempts and costs retained.'))
    print('Registered 72 attempts: three hybrids x24 tasks, including all original16; no new controls.')


async def trial(name):
    sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
    from power_agent.publication_trace_round186 import install_final_only_publication_dump
    install_final_only_publication_dump()
    from scripts import tb21_two_machine_round68 as driver
    driver.SOURCE=SOURCE;driver.MANIFEST=MANIFEST
    await driver.trial(name)


def analyze():
    from scripts import validate_two_sampling_methods_round285 as previous
    m=read(MANIFEST);records=[]
    for row in m['rows']:
        result=previous.outcome_summary(row['outcome']);records.append(dict(row,**result,seconds=previous.elapsed_seconds(row['outcome'])))
    controls=read(m['baseline_reference'])['records'];comparisons={}
    refs=['native_stats','length_thought_native','native_screen_feedback_recipe']
    def compare(selected,arm,reference):
        right={r['task']:r for r in controls if r['arm']==reference and r['valid']}
        pairs=[(r,right[r['task']]) for r in selected if r['valid'] and r['task'] in right]
        return dict(pairs=len(pairs),candidate_successes=sum(a['reward']==1 for a,b in pairs),reference_successes=sum(b['reward']==1 for a,b in pairs),
            wins=sum(a['reward']>b['reward'] for a,b in pairs),losses=sum(a['reward']<b['reward'] for a,b in pairs),
            costs=previous.cost_comparison(selected+controls,arm,reference))
    for arm in ARMS:
        selected=[r for r in records if r['arm']==arm]
        cohorts={}
        for name in ['original16','complement8']:
            part=[r for r in selected if r['stage']==name]
            cohorts[name]=dict(planned=len(part),terminal=sum(r['phase']=='terminal' for r in part),valid=sum(r['valid'] for r in part),successes=sum(r['valid'] and r['reward']==1 for r in part),
                comparisons={ref:compare(part,arm,ref) for ref in refs})
        comparisons[arm]=dict(planned=len(selected),terminal=sum(r['phase']=='terminal' for r in selected),valid=sum(r['valid'] for r in selected),successes=sum(r['valid'] and r['reward']==1 for r in selected),
            comparisons={ref:compare(selected,arm,ref) for ref in refs},cohorts=cohorts)
    result=dict(at=now(),planned=72,terminal=sum(r['phase']=='terminal' for r in records),arms=comparisons,records=records,
        scope=m['scope'],includes_all_original16=True,new_control_runs=0,task_gain_proven=False)
    write(ART/f'tb21_analysis_{TAG}.json',result);return result


def schedule():
    from scripts.validate_two_sampling_methods_round285 import server_info
    info=[server_info(e) for e in ENDPOINTS];write(DEST/'endpoint_readiness.json',info)
    assert all(r['compatible'] for r in info)
    rows=read(MANIFEST)['rows'];children=[]
    for r in rows:
        assert not Path(r['outcome']).parent.exists(),'Never repeat an attempted task'
        log=DEST/(r['name']+'.log')
        with log.open('ab') as stream:
            p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',r['name']],cwd=SOURCE,
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,start_new_session=True)
        children.append((r,p))
    while True:
        write(DEST/'queue.json',dict(at=now(),pid=__import__('os').getpid(),rows=[dict(r,pid=p.pid,exit_code=p.poll()) for r,p in children]))
        analyze()
        if all(p.poll() is not None for r,p in children):break
        time.sleep(25)
    write(DEST/'terminal.json',dict(at=now(),exit_codes=[p.returncode for r,p in children]))


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--prepare',action='store_true');arg.add_argument('--schedule',action='store_true');arg.add_argument('--analyze',action='store_true');arg.add_argument('--trial');args=arg.parse_args()
    if args.prepare:prepare()
    elif args.schedule:schedule()
    elif args.trial:asyncio.run(trial(args.trial))
    elif args.analyze:print(json.dumps({k:v for k,v in analyze().items() if k!='records'}))
