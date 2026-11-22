"""Fixed original8 full tasks: DIRECT evidence vs original THINK, plus2controls."""
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import shutil

from scripts.prepare_public_oracle_round45 import PROTOCOLS

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/evidence_probe_actor_source_round43_20261012'
SOURCE=ROOT/'artifacts/direct_action_actor_source_round48_20261012'
CONFIGS=ROOT/'artifacts/direct_action_configs_round48_20261012'
TRIALS=ROOT/'artifacts/direct_action_trials_round48_20261012'


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve prospective registration')
    before=json.loads((ROOT/'artifacts/public_oracle_owned_queue_round47_20261012.json').read_text())
    assert before['phase']=='terminal_fixed18'
    proof=json.loads((ROOT/'artifacts/early_reference_hook_verification_round48_20261012.json').read_text())
    abi=json.loads((ROOT/'artifacts/direct_action_actual_backend_probe_round48_20261012.json').read_text())
    assert proof['passed']and abi['passed']
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['power_agent/public_oracle_checks.py','power_agent/public_oracle_recovery_agent.py',
        'power_agent/early_reference_observation_agent.py','power_agent/direct_action_reference_agent.py',
        'scripts/run_direct_action_trial_round48.py','scripts/queue_direct_action_round48.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir();prior={r['task']:r for r in old['trials']if r['arm']=='targeted'};rows=[]
    for index,(task,item)in enumerate(sorted(prior.items())):
        protocol=PROTOCOLS.get(task)
        for arm in ['feedback','baseline']+(['withheld']if protocol else[]):
            config=json.loads(Path(item['configuration']).read_text())
            name=f'direct-action-{arm}-{task}-seed2026104801-round48-20261012'
            config.update(trial_name=name,trials_dir=str(TRIALS))
            config['agent'].update(name='direct-action-reference-agent',import_path='power_agent.direct_action_reference_agent:DirectActionReferenceAgent')
            kwargs=config['agent']['kwargs'];kwargs.pop('probe_arm',None)
            endpoint=f'http://109.22.128.{145 if index%2==0 else 152}:18600/v1'
            kwargs.update(api_base=endpoint,sampling_seed=2026104801,cegis_arm=arm,
                direct_action_mode=arm!='baseline',early_candidate_protocol=False,
                public_oracle=protocol if arm!='baseline'else None,
                audit_source_paths=(protocol or{}).get('source_paths',[]),
                experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
            path=CONFIGS/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
            row=dict(item,name=name,arm=arm,seed=2026104801,endpoint=endpoint,configuration=str(path),
                public_task_input_snapshot=str(SOURCE/'task_public_inputs'/task),
                execution_source_snapshot=str(SOURCE),driver_module='scripts.run_direct_action_trial_round48',
                outcome_filename='direct-action-outcome.json',reserved_slots=1)
            rows.append(row)
    qualification=next(r for r in rows if r['arm']=='feedback'and r['task']=='task_000007_eadb8636')
    rows.remove(qualification);random.Random(2026104800).shuffle(rows);rows=[qualification]+rows
    at=datetime.now(timezone.utc).isoformat();registration=ROOT/'artifacts/direct_action_registration_round48_20261012.json'
    manifest=dict(old,at=at,source_snapshot=str(SOURCE),frozen_guide=str(SOURCE/'data/compiled_experiences.json'),
        registration=str(registration),trials=rows,outcome_filename='direct-action-outcome.json')
    record=dict(at=at,phase='registered_before_any_R48fulltask_actor',fixed_cells=18,all_original_eight_tasks=sorted(prior),
        primary='Eight official full-task paired rewards: DIRECT package vs original THINK frozen-guide baseline.',
        secondary='Two eligible public-oracle tasks: DIRECT visible vs equal-paid DIRECT withheld; identical native guide/task/root instructions, mode and budgets.',
        mode_change_explicit=True,weights_guide_temperature_and_native_resources_frozen=True,
        no_shared_early_candidate_advisory_or_budget_receipts_in_any_arm=True,
        intervention='Native official closed empty-thought generation header; original generation/parser/logprob/returned-token machinery. Eligibletasks additionallyfirst-turnpublicI/O<=300inputtokens andtwo-version realcounterexamplefeedback<=400inputtokens.',
        unsupported_tasks='Mode-only treatment, no reference or checker calls.',
        per_trial_allreturned_output_cap=8192,actor_seconds=510,publication_reserve_seconds=90,official_verifier_seconds=600,
        main_seed=2026104801,all18outcomes_retained=True,randomized_remaining_arm_order_seed=2026104800,
        first_qualification_fixed_mechanics_not_reward=True,
        original_full_task_official_tests_unchanged=True,hidden_verifier_used_online=False,
        final_source_collection_readonly_in_publication_reserve=True,
        prior_negative=str(ROOT/'artifacts/public_oracle_final_analysis_round47_20261012.json'),
        native_mode_ABI_proof=str(ROOT/'artifacts/direct_action_actual_backend_probe_round48_20261012.json'),
        Fable_calls=0,development_tasks_already_seen=True,novelty_and_89task_generalization_unproved=True,
        positive_pilot_requires_fresh_identical_protocol_confirmation=True,
        rows=[{k:r[k]for k in ['name','task','arm','seed','endpoint']}for r in rows])
    registration.write_text(json.dumps(record,indent=2)+'\n')
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(source=str(SOURCE),fixed_cells=18,tasks=len(prior),actors_launched=False)))


if __name__=='__main__':main()
