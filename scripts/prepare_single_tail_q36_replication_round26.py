"""Prepare an independent frozen Q36 replication; no actor or VM launch."""
import ast
import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/single_tail_fair_budget_source_round26_20261012'
SOURCE=ROOT/'artifacts/single_tail_q36_source_round26_20261012'
PREPARED=ROOT/'artifacts/single_tail_q36_fixed24_prepare_round26_20261012.json'
REPORT=ROOT/'artifacts/single_tail_q36_replication_prepare_round26_20261012.json'
SCHEDULER=ROOT/'artifacts/single_tail_q36_scheduler_source_round26_20261012'


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    if SOURCE.exists() or PREPARED.exists():
        raise RuntimeError('Independent prepared Q36 namespace already exists; retain it')
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    protocol=json.loads((OLD/'protocol.json').read_text())
    protocol.update(prior='openai/Qwen/Qwen3.6-35B-A3B',endpoint='http://109.22.128.153:18600/v1',
        tokenizer='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',
        trial_namespace=str(ROOT/'artifacts/single_tail_q36_trials_round26_20261012'),
        pilot_training_tasks=['task_000000_c19dda5b'],
        pilot_use='Two c19 argmax/full-guide actual Q36 transport/billing pilots; no quality threshold',
        replication_scope='Cross-model robustness, independently gated; Q36 development ranking is negative',
        endpoint_rule='Public group even:153; odd:157. c19 pilots on153. Model, guide, seed rule and caps fixed.',
        actor_launch_authorized=False,heldout_labels_read=False,heldout_actor_calls=0,
        q35_original_queue_untouched=True)
    write(SOURCE/'protocol.json',protocol)
    original=json.loads((OLD/'driver-manifest.json').read_text())
    manifest=copy.deepcopy(original);manifest.update(source_snapshot=str(SOURCE),source_protocol=str(SOURCE/'protocol.json'),
        endpoint=protocol['endpoint'],frozen_guide=str(SOURCE/'data/compiled_experiences.json'),
        frozen_weights=str(SOURCE/'weights/manifest.json'),trials=[],actor_launch_authorized=False)
    configs=ROOT/'artifacts/single_tail_q36_configs_round26_20261012'
    differences=[]
    for old in original['trials']:
        if old['split']=='training' and not old['task'].endswith('c19dda5b'):continue
        r=copy.deepcopy(old);cfg=json.loads(Path(old['configuration']).read_text());before=copy.deepcopy(cfg)
        name=old['name'].replace('-q35-round26-','-q36-round26-')
        endpoint='http://109.22.128.'+('153'if old['public_instruction_group']%2==0 else'157')+':18600/v1'
        cfg.update(trial_name=name,trials_dir=protocol['trial_namespace'])
        cfg['agent']['model_name']=protocol['prior'];kw=cfg['agent']['kwargs']
        kw.update(api_base=endpoint,experience_index_path=manifest['frozen_guide'])
        kw['llm_kwargs']['tokenizer_path']=protocol['tokenizer']
        path=configs/(name+'.json');write(path,cfg)
        r.update(name=name,configuration=str(path),endpoint=endpoint,
            public_task_input_snapshot=str(SOURCE/'task_public_inputs'/r['task']),
            selection_seed=kw['selection_seed'])
        manifest['trials'].append(r)
        differences.append(dict(name=name,original_configuration=old['configuration'],
            changed_top_fields=['trial_name','trials_dir'],changed_agent_fields=['model_name'],
            changed_agent_kwargs=['api_base','experience_index_path','llm_kwargs.tokenizer_path'],
            fixed_selection_seed=kw['selection_seed'],sampling_seed=kw['sampling_seed']))
    write(SOURCE/'driver-manifest.json',manifest)
    driver=SOURCE/'scripts/run_single_tail_fair_budget_trial.py'
    text=driver.read_text().replace("SOURCE = ROOT / 'artifacts/single_tail_fair_budget_source_round26_20261012'",
        "SOURCE = ROOT / 'artifacts/single_tail_q36_source_round26_20261012'")
    text=text.replace("claim = acquire(manifest['endpoint'], item['reserved_slots'], args.name, 'single-tail-fair-budget')",
        "claim = acquire(configuration['agent']['kwargs']['api_base'], item['reserved_slots'], args.name, 'single-tail-fair-budget')")
    text=text.replace('single_tail_fair_budget_constructor_preflight_round26_20261012','single_tail_q36_constructor_preflight_round26_20261012')
    driver.write_text(text);ast.parse(text)
    scheduler_original=ROOT/'artifacts/single_tail_fair_budget_fixed24_scheduler_source_round26_20261012'
    shutil.copytree(scheduler_original,SCHEDULER,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    helper=SCHEDULER/'scripts/single_tail_fair_budget_queue_support.py'
    text=helper.read_text().replace('single_tail_fair_budget_two_pilot_launch_round26_20261012','single_tail_q36_two_pilot_launch_round26_20261012')
    text=text.replace('single_tail_fair_budget_source_round26_20261012','single_tail_q36_source_round26_20261012').replace('109.22.128.161:18600','109.22.128.153:18600')
    text=text.replace("def pilot_gate():\n", "def pilot_gate():\n    if read_json(RECEIPT) is None:\n        return dict(at=datetime.now(timezone.utc).isoformat(),ready=False,phase='waiting_actual_Q36_pilot_launch',checks=[],no_pilot_reward_threshold=True,automatic_retry=False,boundary='No Q36 launch receipt yet; Q35 actual pilots never substitute')\n")
    helper.write_text(text);ast.parse(text)
    queue=SCHEDULER/'scripts/queue_single_tail_fair_budget_fixed24.py'
    text=queue.read_text().replace('single_tail_fair_budget_fixed24_queue_prepare_round26_20261012','single_tail_q36_fixed24_prepare_round26_20261012')
    text=text.replace('single_tail_fair_budget_fixed24_queue_round26_20261012','single_tail_q36_fixed24_queue_round26_20261012')
    # Original midpoint Q36 has a different endpoint (148); its actual claims
    # still count in the shared registry, without reserving slots on153/157.
    first=text.index('def ready_midpoint_pending():');last=text.index('\n\ndef acquire_fair',first)
    text=text[:first]+"def ready_midpoint_pending():\n    return None  # Original midpoint Q36 runs on148, not these two endpoints.\n"+text[last:]
    text=text.replace('active>=4','active>=8').replace('owned_fairdriver_process_limit=4','owned_fairdriver_process_limit=8')
    queue.write_text(text);ast.parse(text)
    # Frozen actor/module bytes are unchanged; only separate administrative
    # driver/source paths and per-model endpoint routing differ.
    policy_equal=all((SOURCE/x.relative_to(OLD)).read_bytes()==x.read_bytes()for x in(OLD/'power_agent').glob('*.py'))
    assert policy_equal
    rows=[]
    for item in manifest['trials']:
        if item['split']!='heldout':continue
        cfg=json.loads(Path(item['configuration']).read_text());name=item['name']
        rows.append(dict(name=name,task=item['task'],arm=item['arm'],split='heldout',fit_allowed=False,
            public_instruction_group=item['public_instruction_group'],task_weight=.125,endpoint=item['endpoint'],
            reserved_slots=item['reserved_slots'],configuration=item['configuration'],
            trial=str(Path(cfg['trials_dir'])/name),selection_seed=item['selection_seed'],
            argv_after_root_review=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(driver),'--name',name,'--launch']))
    assert len(rows)==24
    prepared=dict(at=datetime.now(timezone.utc).isoformat(),passed=False,phase='awaiting_independent_public_input_preflight',rows=rows,
        fixed_tasks=8,fixed_trials=24,source_manifest=str(SOURCE/'driver-manifest.json'),source_snapshot=str(SOURCE),
        actor_launch_authorized=False,heldout_actor_calls=0,VM_calls=0,pilot_reward_threshold_used=False,
        automatic_retry=False,actual_shared_endpoint_slot_cap=4,owned_fairdriver_process_limit=8,
        required_actual_Q36_pilots=str(ROOT/'artifacts/single_tail_q36_two_pilot_launch_round26_20261012.json'),
        queue_launch_argv_after_root_review=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(queue),'--launch'])
    write(PREPARED,prepared)
    pilots=[r for r in manifest['trials']if r['split']=='training'and r['arm']in('argmax','full_guide')]
    report=dict(at=prepared['at'],phase='concrete_Q36_sources_configs_without_launch',source_snapshot=str(SOURCE),
        source_manifest=str(SOURCE/'driver-manifest.json'),queue_prepare=str(PREPARED),scheduler_snapshot=str(SCHEDULER),
        policy_module_bytes_equal_to_reviewed_Q35_freeze=policy_equal,configuration_differences=differences,
        model='Qwen/Qwen3.6-35B-A3B',Q36_development_ranking_negative=True,temperature_tuned=False,
        required_actual_Q36_pilot_gate=True,reused_Q35_actual_model_gate=False,
        generic_zero_model_native_mechanics_proof_only=manifest['required_native_canary'],
        pilot_argv_after_root_review=[['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(driver),'--name',r['name'],'--launch']for r in pilots],
        actor_calls=0,VM_calls=0,heldout_labels_read=False,original_Q35_sources_or_configs_modified=False)
    write(REPORT,report)
    print(json.dumps(dict(report=str(REPORT),source=str(SOURCE),configurations=len(manifest['trials']),actors=0,VMs=0)))


if __name__=='__main__':main()
