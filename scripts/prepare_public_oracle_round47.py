"""Freeze a public-only, prospectively paired oracle-recovery experiment."""
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/evidence_probe_actor_source_round43_20261012'
SOURCE=ROOT/'artifacts/public_oracle_actor_source_round47_20261012'
CONFIGS=ROOT/'artifacts/public_oracle_configs_round47_20261012'
TRIALS=ROOT/'artifacts/public_oracle_trials_round47_20261012'
PROTOCOLS={
 'task_000007_eadb8636':dict(mode='binary_i32_f32',oracle_argv=['/app/cleaner_oracle'],candidate_argv=['/home/user/cleaner'],candidate_path='/home/user/cleaner',source_paths=['/home/user/cleaner.c']),
 'task_000005_162ed362':dict(mode='text_line',oracle_argv=['/app/oracle_transform'],candidate_argv=['python3','/home/user/transform.py'],candidate_path='/home/user/transform.py',source_paths=['/home/user/transform.py'])}


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve frozen registration')
    proof=json.loads((ROOT/'artifacts/early_reference_hook_verification_round47_20261012.json').read_text())
    assert proof['passed']and all(r['actual_native_two_turn_publication']for r in proof['scenarios'])
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['power_agent/public_oracle_checks.py','power_agent/public_oracle_recovery_agent.py','power_agent/early_reference_observation_agent.py',
        'scripts/run_public_oracle_trial_round47.py','scripts/queue_public_oracle_round47.py','scripts/verify_early_reference_observation_round47.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir();rows=[]
    prior={r['task']:r for r in old['trials']if r['arm']=='targeted'}
    for seed_index,seed in enumerate([2026104701,2026104702,2026104703]):
        for task_index,(task,protocol)in enumerate(PROTOCOLS.items()):
            for arm in ['feedback','withheld','baseline']:
                item=prior[task];config=json.loads(Path(item['configuration']).read_text())
                name=f'public-oracle-{arm}-{task}-seed{seed}-round47-20261012'
                config.update(trial_name=name,trials_dir=str(TRIALS))
                config['agent'].update(name='early-reference-observation-agent',import_path='power_agent.early_reference_observation_agent:EarlyReferenceObservationAgent')
                kwargs=config['agent']['kwargs'];kwargs.pop('probe_arm',None)
                endpoint=f'http://109.22.128.{145 if(seed_index+task_index)%2==0 else 152}:18600/v1'
                kwargs.update(early_candidate_protocol=arm!='baseline',cegis_arm=arm,public_oracle=protocol if arm!='baseline' else None,audit_source_paths=protocol['source_paths'],sampling_seed=seed,api_base=endpoint,
                    experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
                path=CONFIGS/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
                row=copy.deepcopy(item)
                row.update(name=name,arm=arm,seed=seed,endpoint=endpoint,configuration=str(path),
                    public_task_input_snapshot=str(SOURCE/'task_public_inputs'/task),
                    execution_source_snapshot=str(SOURCE),driver_module='scripts.run_public_oracle_trial_round47',
                    outcome_filename='public-oracle-outcome.json',reserved_slots=1)
                rows.append(row)
    import random
    first=rows[0];rest=rows[1:];random.Random(2026104700).shuffle(rest);rows=[first]+rest
    manifest=dict(old,at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(SOURCE),
        frozen_guide=str(SOURCE/'data/compiled_experiences.json'),trials=rows,
        outcome_filename='public-oracle-outcome.json',
        registration=str(ROOT/'artifacts/public_oracle_registration_round47_20261012.json'))
    registration=dict(shared_early_candidate_protocol_in_feedback_and_withheld=True,shared_postaction_candidate_and_budget_receipts_in_feedback_and_withheld=True,initial_reference_measurement=True,baseline_is_original_policy=True,prior_negative_results=str(ROOT/'artifacts/public_oracle_package_analysis_round46_20261012.json'),at=manifest['at'],phase='registered_before_any_full_task_actor',
        fixed_cells=18,tasks=list(PROTOCOLS),main_seeds=[2026104701,2026104702,2026104703],
        arms=['feedback','withheld','baseline'],primary='All six paired feedback/withheld and feedback/original-baseline official full-task rewards on public-oracle tasks; retain every once-attempted result and unknown.',
        intervention='One actual public-reference measurement after the first executed ordinary action, even without a candidate, expose <=300 input tokens only in feedback; then check actual runnable candidate after ordinary actions; at most two mtime+size versions, 10s each; >=1024 output tokens and20s remaining; expose <=200 tokens of actual witnesses per check, <=400 total. No generated tests or auxiliary LLM calls.',
        comparison='Withheld runs identical initial reference queries and public checker, hides measured I/O and counterexamples, retains original completion; baseline runs original guide policy with no added protocol or oracle queries; only oracle feedback/rescinding differs. Same endpoint within pair.',
        per_trial_output_cap=8192,actor_seconds=510,publication_reserve_seconds=90,official_verifier_seconds=600,
        no_extra_repair_budget=True,reference_only_from_original_public_instruction=True,
        guide_weights_decoder_and_native_resources_frozen=True,actual_rpc_accounting=True,
        feedback_tokens_are_input_not_generated_output=True,checker_time_charged_to_actor=True,
        hidden_tests_used_online=False,reference_runtime_delegation_not_accepted=True,Fable_calls=0,
        no_claim_for_six_tasks_without_oracle=True,
        qualification_is_mechanical_not_reward=True,
        known_development_tasks=True,novelty_and_generalization_unproved=True,
        hypotheses='Real witnesses can induce useful repairs; if none exposed, mechanism not exercised. A finite checker pass alone never proves task success.',
        unsupported_task_behavior='Returns native transition unchanged; stochastic independent runs need not have equal outcomes.',
        rows=[{k:r[k]for k in ['name','task','arm','seed','endpoint']}for r in rows])
    registration['public_protocol_sources']={task:dict(original_instruction_path=str(SOURCE/'task_public_inputs'/task/'instruction.md'),verbatim_public_instruction=(SOURCE/'task_public_inputs'/task/'instruction.md').read_text())for task in PROTOCOLS}
    Path(manifest['registration']).write_text(json.dumps(registration,indent=2)+'\n')
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(source=str(SOURCE),cells=len(rows),actors_launched=False)))


if __name__=='__main__':main()
