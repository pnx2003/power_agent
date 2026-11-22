"""Register new TerminalBench confirmations without reusing exploratory scores."""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign
from scripts.run_terminal_research_round335 import SOURCE, build_config
from power_agent.research_sampling_round326 import POLICIES


def extend(plan,tasks):
    if 'terminal_extension_round335' in plan:return plan
    plan=json.loads(json.dumps(plan))
    plan['diagnostic_tasks']['terminalbench']=campaign.subset(tasks,24)
    def add(policy,seed,scope):
        plan['jobs'].append(dict(id=f"{len(plan['jobs'])+1:02d}_terminalbench_{policy}_s{seed}",
            benchmark='terminalbench',policy=policy,seed=seed,scope=scope,phase='queued',
            tasks=tasks if scope=='full' else plan['diagnostic_tasks']['terminalbench']))
    for seed in (111,222,333):
        for policy in ('fixed_native','fixed_base','method','fixed_general','fixed_explore'):add(policy,seed,'full')
    for seed in (111,222):
        for policy in ('recovery_only','length_only','random_trigger','full_reply_recovery','temperature_only'):add(policy,seed,'diagnostic')
    for policy in ('method_boundary4096','method_boundary16384'):add(policy,111,'diagnostic')
    plan['policies']={k:vars(v) for k,v in POLICIES.items()}
    plan['primary_metrics']['terminalbench']='Official task success rate, averaged over identical valid tasks.'
    plan['terminal_extension_round335']=dict(at=campaign.now(),jobs_added=27,total_jobs=len(plan['jobs']),
        tasks=len(tasks),diagnostic_tasks=24,main_seeds=[111,222,333],ablation_seeds=[111,222],
        prior_results='Historical round295/299/302 results remain exploratory; all new evaluation rollouts are fresh.',
        primary_contrasts=['method minus fixed_native (historical unrestricted T1 reference)','method minus fixed_base (coding T0.6 reference)'],
        native_reference=dict(temperature=1.,top_p=1.,top_k=-1,presence_penalty=0.),
        task_selection='All 89 tasks for main comparisons; alphabetically spaced 24 for diagnostics; no score-based selection.',
        resources='Same original task CPU/memory, prompts, verifier, timeouts and 80000 reply-token cap in every TerminalBench condition.',
        seed_note='Actual per-request native sampling seeds now recorded. Historical sampling_seed=None is not reused as seeded evidence.',
        retry='First valid official grade retained, including zero and graded AgentTimeoutError. Infrastructure outcomes unknown, up to 3 attempts.',
        cost='Include every physical attempt and distinguish incomplete telemetry; no speed claim from elapsed trial duration.',
        admission='Run after existing 48 batches; exclusive campaign controller, at most 8 live actors per ready model endpoint.',
        source_snapshot=str(SOURCE),execution_script='scripts/run_terminal_research_round335.py')
    return plan


def main():
    path=campaign.D/'plan.json';old=json.loads(path.read_text())
    if 'terminal_extension_round335' in old:
        print('Already registered');return
    historical=json.loads((ROOT/'artifacts/tb21_analysis_hybrid_missing_refill_round302_20261018.json').read_text())
    rows=[r for r in historical['records'] if r['arm']=='hybrid_thought05']
    tasks=sorted(r['task'] for r in rows)
    if len(tasks)!=89 or len(set(tasks))!=89:raise RuntimeError('Expected exactly 89 task templates')
    templates={r['task']:json.loads(Path(r['configuration']).read_text()) for r in rows}
    previous=json.loads((ROOT/'artifacts/tb21_manifest_hybrid_missing_refill_round302_20261018.json').read_text())
    if not SOURCE.exists():shutil.copytree(previous['source_snapshot'],SOURCE,ignore=shutil.ignore_patterns('__pycache__'))
    for source in ['power_agent/tb21_registered_sampling_round335.py','power_agent/research_sampling_round326.py',
                   'scripts/terminal_trial_entry_round335.py','scripts/hybrid_refill_environment_round302.py']:
        target=SOURCE/source;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/source,target)
    for task in tasks:
        public=SOURCE/'task_public_inputs'/task;public.mkdir(parents=True,exist_ok=True)
        for name in ['instruction.md','task.toml']:
            shutil.copyfile(Path(templates[task]['task']['path'])/name,public/name)
    campaign.write(SOURCE/'templates.json',templates)
    result=extend(old,tasks)
    # Validate all prospective configurations with the same Harbor model as execution.
    generated=[]
    for job in result['jobs']:
        if job['benchmark']!='terminalbench':continue
        for task in job['tasks']:
            c=build_config(templates[task],job,task,'http://127.0.0.1:18610/v1','registration-check',campaign.D/'registration_check')
            if c['agent']['kwargs']['llm_kwargs']['max_tokens']!=80000:raise RuntimeError('Reply cap changed')
            archive=Path(c['environment']['kwargs']['original_archive'])
            if not archive.exists():raise RuntimeError(f'Missing original task image archive: {archive}')
            generated.append(c)
    campaign.write(SOURCE/'config_validation_inputs.json',generated)
    import subprocess
    code="import json;from harbor.models.trial.config import TrialConfig;from pathlib import Path;p=Path("+repr(str(SOURCE/'config_validation_inputs.json'))+");rows=json.loads(p.read_text());[TrialConfig.model_validate(r) for r in rows];print('Validated',len(rows),'trial configurations')"
    subprocess.run(['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-c',code],check=True,cwd=ROOT)
    shutil.copyfile(path,campaign.D/'plan_before_round335.json')
    campaign.write(path,result)
    for source in ['scripts/register_terminal_research_round335.py','scripts/run_terminal_research_round335.py',
                   'scripts/run_research_supplement_round326.py','scripts/summarize_research_supplement_round326.py']:
        target=campaign.D/'source_round335'/source;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/source,target)
    print(json.dumps(dict(total_jobs=len(result['jobs']),terminalbench_jobs=27,new_trials=len(generated),snapshot=str(SOURCE)),indent=2))


if __name__=='__main__':main()
