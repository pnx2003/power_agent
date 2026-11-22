"""Freeze a public-only, prospectively paired oracle-recovery experiment."""
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/evidence_probe_actor_source_round43_20261012'
SOURCE=ROOT/'artifacts/public_oracle_actor_source_round46_20261012'
CONFIGS=ROOT/'artifacts/public_oracle_configs_round46_20261012'
TRIALS=ROOT/'artifacts/public_oracle_trials_round46_20261012'
PROTOCOLS={
 'task_000007_eadb8636':dict(mode='binary_i32_f32',oracle_argv=['/app/cleaner_oracle'],candidate_argv=['/home/user/cleaner'],candidate_path='/home/user/cleaner',source_paths=['/home/user/cleaner.c']),
 'task_000005_162ed362':dict(mode='text_line',oracle_argv=['/app/oracle_transform'],candidate_argv=['python3','/home/user/transform.py'],candidate_path='/home/user/transform.py',source_paths=['/home/user/transform.py'])}


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Preserve frozen registration')
    proof=json.loads((ROOT/'artifacts/public_oracle_hook_verification_round46_20261012.json').read_text())
    assert proof['passed']and all(r['actual_native_two_turn_publication']for r in proof['scenarios'])
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['power_agent/public_oracle_checks.py','power_agent/public_oracle_recovery_agent.py',
        'scripts/run_public_oracle_trial_round46.py','scripts/queue_public_oracle_round46.py','scripts/verify_public_oracle_recovery_round46.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir();rows=[]
    prior={r['task']:r for r in old['trials']if r['arm']=='targeted'}
    for seed_index,seed in enumerate([2026104601,2026104602,2026104603]):
        for task_index,(task,protocol)in enumerate(PROTOCOLS.items()):
            for arm in ['feedback','withheld']:
                item=prior[task];config=json.loads(Path(item['configuration']).read_text())
                name=f'public-oracle-{arm}-{task}-seed{seed}-round46-20261012'
                config.update(trial_name=name,trials_dir=str(TRIALS))
                config['agent'].update(name='public-oracle-recovery-agent',import_path='power_agent.public_oracle_recovery_agent:PublicOracleRecoveryAgent')
                kwargs=config['agent']['kwargs'];kwargs.pop('probe_arm',None)
                endpoint=f'http://109.22.128.{145 if(seed_index+task_index)%2==0 else 152}:18600/v1'
                kwargs.update(early_candidate_protocol=True,cegis_arm=arm,public_oracle=protocol,sampling_seed=seed,api_base=endpoint,
                    experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
                path=CONFIGS/(name+'.json');path.write_text(json.dumps(config,indent=2)+'\n')
                row=copy.deepcopy(item)
                row.update(name=name,arm=arm,seed=seed,endpoint=endpoint,configuration=str(path),
                    public_task_input_snapshot=str(SOURCE/'task_public_inputs'/task),
                    execution_source_snapshot=str(SOURCE),driver_module='scripts.run_public_oracle_trial_round46',
                    outcome_filename='public-oracle-outcome.json',reserved_slots=1)
                rows.append(row)
    manifest=dict(old,at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(SOURCE),
        frozen_guide=str(SOURCE/'data/compiled_experiences.json'),trials=rows,
        outcome_filename='public-oracle-outcome.json',
        registration=str(ROOT/'artifacts/public_oracle_registration_round46_20261012.json'))
    registration=dict(shared_early_candidate_protocol=True,shared_postaction_candidate_and_budget_receipts=True,prior_negative_results=str(ROOT/'artifacts/public_oracle_final_analysis_round45_20261012.json'),at=manifest['at'],phase='registered_before_any_full_task_actor',
        fixed_cells=12,tasks=list(PROTOCOLS),main_seeds=[2026104601,2026104602,2026104603],
        arms=['feedback','withheld'],primary='All six paired official full-task rewards on public-oracle tasks; retain every once-attempted result and unknown.',
        intervention='Check actual runnable candidate immediately after an executed ordinary action; at most two mtime+size versions, 10s each; >=1024 output tokens and20s remaining; expose <=200 tokens of actual witnesses per check, <=400 total. No generated tests or auxiliary LLM calls.',
        comparison='Withheld runs identical public checker, hides all results, retains original completion; only oracle feedback/rescinding differs. Same endpoint within pair.',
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
