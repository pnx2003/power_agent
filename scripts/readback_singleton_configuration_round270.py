"""CPU-only original configuration fidelity and future67 template readback."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import tomllib

from harbor.models.trial.config import TrialConfig

ROOT=Path('/cpfs01/pnx/power_agent')
ART=ROOT/'artifacts'
TAG='qwen35_singleton_length_screen_round269_20261017'
IMPORTS={a:'power_agent.code_recipe_sampling_round157:CodeRecipeAgent' for a in ['native_stats','code_recipe']}
IMPORTS.update({a:'power_agent.singleton_length_thought_round264:SingletonLengthThoughtAgent' for a in
               ['singleton_length_thought_native','chunk_length_thought_control']})


def preserved(config):
    c=copy.deepcopy(config)
    for k in ['trial_name','trials_dir']:c.pop(k,None)
    for k in ['name','concurrency_group','import_path']:c['agent'].pop(k,None)
    for k in ['experiment_arm','api_base','repair_index_path','experience_index_path']:c['agent']['kwargs'].pop(k,None)
    return c


def main():
    manifest=json.loads((ART/f'tb21_manifest_{TAG}.json').read_text())
    protocol=json.loads(Path(manifest['source_protocol']).read_text())
    checks=[]
    for row in manifest['rows']:
        spec=next(r for r in protocol['rows'] if r['task']==row['task'] and r['arm']==row['arm'])
        current=json.loads(Path(row['configuration']).read_text())
        original=json.loads(Path(spec['original_configuration']).read_text())
        valid=TrialConfig.model_validate(current)
        task=tomllib.loads((Path(current['task']['path'])/'task.toml').read_text())
        ok=(preserved(current)==preserved(original)
            and current['agent']['import_path']==IMPORTS[row['arm']]
            and current['agent']['kwargs']['experiment_arm']==row['arm']
            and current['agent']['kwargs']['api_base']==spec['endpoint']
            and current['agent']['kwargs']['llm_kwargs']['max_tokens']==80000
            and current['agent']['kwargs']['sampling_budget_sec']==task['agent']['timeout_sec']
            and current['environment_build_timeout_multiplier']==10.
            and current['agent'].get('override_timeout_sec') is None)
        assert ok,(row['task'],row['arm'])
        checks.append(dict(task=row['task'],arm=row['arm'],endpoint=row['endpoint'],original_fields_preserved=ok,
            agent_timeout=task['agent']['timeout_sec'],verifier_timeout=task['verifier']['timeout_sec'],
            request_timeout=current['agent']['kwargs']['llm_kwargs']['request_timeout_sec'],
            boundary_reserve=current['agent']['kwargs']['sampling_boundary_reserve_sec']))
    p=json.loads((ART/'sampling_feedback_confirmation_protocol_round235_20261017.json').read_text())
    original89=json.loads((ROOT/p['source_original89']).read_text())
    source=ART/'tb21_source_qwen35_feedback_confirmation_round235_20261017'
    templates=[]
    for item in p['endpoint_assignment']:
        original_row=next(r for r in original89['rows'] if r['task']==item['task'])
        original=json.loads(Path(original_row['configuration']).read_text())
        for arm in ['singleton_length_thought_native','native_stats','code_recipe']:
            config=copy.deepcopy(original)
            implementation=next(r for r in manifest['rows'] if r['arm']==arm)
            implementation_config=json.loads(Path(implementation['configuration']).read_text())
            original_kwargs=config['agent']['kwargs'];implementation_kwargs=implementation_config['agent']['kwargs']
            task_specific={'experiment_arm','api_base','sampling_budget_sec','sampling_boundary_reserve_sec',
                           'llm_kwargs','experience_index_path','repair_index_path'}
            assert all(original_kwargs.get(k)==implementation_kwargs.get(k)
                for k in set(original_kwargs)|set(implementation_kwargs) if k not in task_specific)
            assert {k:v for k,v in original_kwargs['llm_kwargs'].items() if k!='request_timeout_sec'}=={
                k:v for k,v in implementation_kwargs['llm_kwargs'].items() if k!='request_timeout_sec'}
            name=f"tb21-{arm}-{item['task']}-qwen35_feedback_confirmation_round235_20261017"
            config.update(trial_name=name,trials_dir=str(ART/'tb21_trials_qwen35_feedback_confirmation_round235_20261017'))
            config['agent'].update(name='confirmation-'+arm,concurrency_group=name,import_path=IMPORTS[arm])
            config['agent']['kwargs'].update(experiment_arm=arm,api_base=item['endpoint'],
                repair_index_path=str(source/'repair_memory.json'),experience_index_path=str(source/'compiled_training_experience.json'))
            TrialConfig.model_validate(config)
            assert preserved(config)==preserved(original)
            assert config['agent']['kwargs']['llm_kwargs']['max_tokens']==80000
            assert config['environment_build_timeout_multiplier']==10.
            templates.append(dict(task=item['task'],arm=arm,endpoint=item['endpoint'],config=config))
    assert len(checks)==64 and len(templates)==201
    assert {r['task'] for r in templates}.isdisjoint(manifest['tasks'])
    out=ART/'singleton_length_priority_integration_round269_20261017'
    (out/'dry_confirmation_templates.json').write_text(json.dumps(templates)+'\n')
    result=dict(at=datetime.now(timezone.utc).isoformat(),all64_original_fields_preserved=True,
        formal_configs=64,dry_confirmation_templates=201,checks=checks,
        original_task_budget_reserve_request_timeout_preserved=True,
        original89_coverage_amendment_unchanged=True,new_model_calls=0,new_environment_calls=0,
        scope='CPU schema and exact original-field comparison; no confirmation manifest, task or model calls. '
              'Newtrial wiring only changed at declared arm/import/name/result/API/memory-index paths. '
              'All original resource, task-specific agent/verifier/request limits and build10 retained.')
    (ART/'singleton_length_configuration_readback_round270_20261017.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))


if __name__=='__main__':main()
