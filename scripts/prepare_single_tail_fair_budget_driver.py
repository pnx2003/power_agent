"""Freeze concrete R26 arms and their native sources; no actor/VM calls."""
import copy
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path('/cpfs01/pnx/power_agent')
PROTOCOL = ROOT / 'artifacts/single_tail_fair_budget_protocol_round26_20261012.json'
SOURCE = ROOT / 'artifacts/single_tail_fair_budget_source_round26_20261012'
OUT = ROOT / 'artifacts/single_tail_fair_budget_driver_prepare_round26_20261012.json'


def freeze():
    p = json.loads(PROTOCOL.read_text())
    original = Path(p['native_source'])
    SOURCE.mkdir(parents=True, exist_ok=True)
    copied = []
    def retain(src, target):
        dest = SOURCE / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.read_bytes() != src.read_bytes():
            raise RuntimeError('Existing frozen source differs; do not overwrite reviewed freeze: ' + str(dest))
        dest.write_bytes(src.read_bytes()); copied.append(dict(original=str(src), frozen=str(dest), bytes=dest.stat().st_size))
    for src in original.rglob('*.py'):
        retain(src, src.relative_to(original))
    extra = ['scripts/prototype_round25_same_slot_single_tail.py',
             'power_agent/frozen_initial_head_single_tail.py',
             'scripts/frozen_initial_head_potential_client.py',
             'scripts/single_tail_fair_budget_support.py',
             'scripts/run_single_tail_fair_budget_trial.py',
             'scripts/probe_tmax_training_environment.py',
             'scripts/cache_tmax_native_training_images.py',
             'scripts/shared_endpoint_actor_reservations.py',
             'scripts/paired_ready_capacity_waiters.py']
    for path in extra: retain(ROOT / path, Path(path))
    # Native policy imports these original framework helpers. Installed Harbor,
    # AgentBay SDK and pnx remain the unchanged current shared runtime.
    bench = Path('/cpfs01/pnx/terminal-bench-2-1')
    for path in ['research/agents/public_prefix_branch_smc_20260830.py',
                 'research/sampling/public_prefix_branch_smc.py',
                 'research/sampling/public_prefix_data.py',
                 'research/sampling/validate_public_prefix_artifact.py']:
        retain(bench / path, Path(path))
    retain(bench/'research/__init__.py',Path('research/__init__.py'))
    for src in (bench/'research/sampling').rglob('*.py'):
        if not (SOURCE/src.relative_to(bench)).exists():retain(src,src.relative_to(bench))
    retain(PROTOCOL, Path('protocol.json'))
    retain(Path(p['guide']), Path('data/compiled_experiences.json'))
    weights = Path(p['weights']).parent
    for src in weights.iterdir():
        if src.is_file(): retain(src, Path('weights') / src.name)
    template = json.loads((ROOT / 'artifacts/research-v8b-guide-vulnerable-secret-seed2026108800-remote148-20261011.json').read_text())
    rows = copy.deepcopy(p['rows'])
    allgroups = json.loads((ROOT / 'artifacts/paired_training_cohort16_initial_head_barrier_protocol_20261011.json').read_text())['rows']
    for task in p['pilot_training_tasks']:
        row = copy.deepcopy(next(r for r in allgroups if r['task'] == task))
        row['fit_allowed'] = False
        if task.endswith('c19dda5b'):
            row['cache_record'] = str(ROOT / 'artifacts/tmax_native_training_image_cache_public_base_retry_20261011' / (task+'.json'))
            row['source_preparation'] = str(ROOT / 'artifacts/tmax_training_environment_probe_c19_original_base_retry_20261011.json')
        else:
            row['cache_record'] = str(ROOT / 'artifacts/tmax_native_training_image_cache_prepared_warm_20261011' / (task+'.json'))
            row['source_preparation'] = str(ROOT / 'artifacts/tmax_training_environment_probe_f8_exact_image_warm_canary_20261011.json')
        rows.append(row)
    trials=[]; differences=[]
    configs=ROOT/'artifacts/single_tail_fair_budget_configs_round26_20261012'; configs.mkdir(exist_ok=True)
    for row in rows:
        public=Path('task_public_inputs')/row['task']
        for name in ('instruction.md','task.toml'):
            retain(Path(row['task_path'])/name,public/name)
        for src in (Path(row['task_path'])/'environment').rglob('*'):
            if src.is_file():retain(src,public/'environment'/src.relative_to(Path(row['task_path'])/'environment'))
        for arm in p['arms']:
            name='single-tail-'+row['split']+'-'+row['task']+'-'+arm+'-q35-round26-20261012'
            agent=copy.deepcopy(template['agents'][0])
            agent.update(import_path='power_agent.frozen_initial_head_single_tail:FrozenInitialHeadSingleTail', model_name=p['prior'], name=arm)
            kw=agent['kwargs']
            removed={key:kw.pop(key) for key in list(kw) if key.startswith('collection_') or key.startswith('head_barrier_') or key.startswith('midpoint_')}
            kw.update(api_base=p['endpoint'], sampling_seed=p['frozen_seed'],
                sampling_budget_sec=600., total_token_limit=8192, sampling_mode='guide',
                experience_index_path=str(SOURCE/'data/compiled_experiences.json'),
                selector_mode=arm, protocol_seconds=510., scorer_token_reserve=0,
                selection_seed=p['selection_seed']+104729*row['public_instruction_group'])
            kw['llm_kwargs']['tokenizer_path']=p['tokenizer']
            if arm!='full_guide':
                kw.update(scorer_socket='/tmp/power-agent-initial-head-potential-round26.sock', scorer_timeout_seconds=30.)
            env=copy.deepcopy(template['environment'])
            env['import_path']='scripts.single_tail_fair_budget_support:SingleTailCachedEnvironment'
            env['kwargs'].pop('hf_endpoint',None)
            env['kwargs'].update(native_image_cache=str(Path(row['cache_record']).parent),score_before_artifact_collection=True)
            config=dict(task=dict(path=row['task_path']),trial_name=name,trials_dir=p['trial_namespace'],
                agent=agent,environment=env,verifier=copy.deepcopy(template['verifier']),
                timeout_multiplier=1.0,environment_build_timeout_multiplier=10.0)
            path=configs/(name+'.json')
            if path.exists() and json.loads(path.read_text())!=config: raise RuntimeError('Do not overwrite different prepared configuration')
            path.write_text(json.dumps(config,indent=2)+'\n')
            trials.append(dict(name=name,task=row['task'],split=row['split'],fit_allowed=False,
                public_instruction_group=row['public_instruction_group'],arm=arm,
                configuration=str(path),cache_record=row['cache_record'],source_preparation=row['source_preparation'],
                public_task_input_snapshot=str(SOURCE/public),
                reserved_slots=1 if arm=='full_guide' else 2,
                pilot_scope='transport_and_billing_only' if row['split']=='training' else 'untouched_heldout8'))
            differences.append(dict(name=name,removed_collection_only_kwargs=removed,
                changed_agent_kwargs={k:dict(original=template['agents'][0]['kwargs'].get(k),prepared=v)
                    for k,v in kw.items() if template['agents'][0]['kwargs'].get(k)!=v}))
    manifest=dict(at=datetime.now(timezone.utc).isoformat(),phase='frozen_not_launched',
        source_snapshot=str(SOURCE),source_protocol=str(PROTOCOL),endpoint=p['endpoint'],
        required_native_canary=str(ROOT/'artifacts/round26_same_slot_single_tail_native_c19_fixedguide_20261012/report.json'),
        scorer_parity_proof=p['scorer_parity_proof'],frozen_guide=str(SOURCE/'data/compiled_experiences.json'),
        weights=p['weights'],frozen_weights=str(SOURCE/'weights/manifest.json'),trials=trials,
        scorer_request_ledger=str(ROOT/'artifacts/initial_head_potential_service_round26_20261012/requests.jsonl'),
        actor_calls=0,VM_calls=0,actor_launch_authorized=False,
        runtime_boundary='Installed Harbor/AgentBay SDK/pnx are current shared runtime, not an archived-version certification')
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report=dict(at=manifest['at'],phase='concrete_configs_frozen_without_launch',source_snapshot=str(SOURCE),
        manifest=str(SOURCE/'driver-manifest.json'),configurations=len(trials),heldout_tasks=8,pilot_tasks=2,
        native_original_python_files=sum(1 for x in copied if str(original) in x['original']),
        native_original_source_byte_equal=all(Path(x['original']).read_bytes()==Path(x['frozen']).read_bytes() for x in copied),
        copied_sources=copied,configuration_differences=differences,actor_calls=0,VM_calls=0,
        launch_gate='Explicit root authorization plus corrected native passed+cleanup and shared endpoint capacity; prepare is no launch',
        launch_argv=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(SOURCE/'scripts/run_single_tail_fair_budget_trial.py'),
                     '--name',trials[-3]['name'],'--launch'])
    OUT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(OUT),source=str(SOURCE),trials=len(trials),actor_calls=0,VM_calls=0)))
    return report


if __name__=='__main__':freeze()
