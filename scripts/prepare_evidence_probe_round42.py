"""Register every original eight task in three arms before launching actors."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

ROOT=Path('/cpfs01/pnx/power_agent')
OLD=ROOT/'artifacts/prefix128_actor_source_round37_20261012'
SOURCE=ROOT/'artifacts/evidence_probe_actor_source_round42_20261012'
CONFIGS=ROOT/'artifacts/evidence_probe_configs_round42_20261012'
TRIALS=ROOT/'artifacts/evidence_probe_trials_round42_20261012'


def main():
    if SOURCE.exists() or CONFIGS.exists():
        raise RuntimeError('Preserve the registered experiment')
    old=json.loads((OLD/'driver-manifest.json').read_text())
    shutil.copytree(OLD,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['power_agent/evidence_probe_agent.py','scripts/run_evidence_probe_trial_round42.py',
                 'scripts/queue_evidence_probe_round42.py','scripts/verify_evidence_probe_round42.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir()
    prior={r['task']:r for r in old['trials'] if r['arm']=='pair_mh'}
    rows=[]
    for task_index,(task,item) in enumerate(sorted(prior.items())):
        for arm_index,arm in enumerate(['targeted','withheld','baseline']):
            configuration=json.loads(Path(item['configuration']).read_text())
            name=f'evidence-probe-{arm}-{task}-q36-round42-20261012'
            configuration.update(trial_name=name,trials_dir=str(TRIALS))
            configuration['agent'].update(name='evidence-probe-agent',import_path='power_agent.evidence_probe_agent:EvidenceProbeAgent')
            kwargs=configuration['agent']['kwargs']
            for key in ['prefix_variant','pair_judge_selection_seed','pair_judge_presentation_seed']:
                kwargs.pop(key,None)
            endpoint=f'http://109.22.128.{145 if (task_index+arm_index)%2==0 else 152}:18600/v1'
            kwargs.update(api_base=endpoint,probe_arm=arm,experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
            # This fixed prospective experiment uses a common explicit grading
            # timeout after the unchanged actor deadline. It does not replay or
            # alter previous timed-out outcomes.
            configuration['verifier']['override_timeout_sec']=600
            path=CONFIGS/(name+'.json');path.write_text(json.dumps(configuration,indent=2)+'\n')
            row=copy.deepcopy(item)
            row.update(name=name,arm=arm,configuration=str(path),endpoint=endpoint,reserved_slots=1,
                public_task_input_snapshot=str(SOURCE/'task_public_inputs'/task),
                outcome_filename='evidence-probe-outcome.json')
            rows.append(row)
    manifest=dict(copy.deepcopy(old),at=datetime.now(timezone.utc).isoformat(),
        source_snapshot=str(SOURCE),frozen_guide=str(SOURCE/'data/compiled_experiences.json'),trials=rows,
        outcome_filename='evidence-probe-outcome.json',original_R37_manifest=str(OLD/'driver-manifest.json'),
        registration=str(ROOT/'artifacts/evidence_probe_registration_round42_20261012.json'))
    registration=dict(at=manifest['at'],phase='registered_before_any_full_task_actor',
        tasks=sorted(prior),arms=['targeted','withheld','baseline'],fixed_cells=24,
        same_35B_weights_guide_decoder_main_seed_and_native_profile=True,
        main_seed=2026102691,per_trial_allreturned_output_cap=8192,
        actor_seconds=510,publication_reserve_seconds=90,grading_timeout_seconds=600,
        grading_timeout_reason='Previous fixed8 official oracle fuzz verifier exceeded its original120s; common prospective cap, outside actor clock, all arms use unchanged official tests.',
        intervention='First concrete uncertain-state primary action after at least one observed turn, no pending completion,4096remaining output tokens and120seconds left; one512token precommitted diagnostic, one2second pipefail probe; only unique full-output prediction supports alternative.',
        outcome='Original full-task official verifier reward, all8tasks included. Missing/infrastructure grades remain unknown; no substitution with local contract success.',
        comparisons=['targeted vs equal-paid withheld','targeted vs fresh guided baseline'],
        no_candidate_value_critic=True,no_RL_training=True,Fable_calls=0,
        all_extra_generation_and_actor_execution_time_charged=True,
        independent_realized_trajectories_across_arms=True,
        development_tasks_already_seen=True,generalization_or_novelty_unproved=True,
        admission='Balanced endpoints,at most4per endpoint and8total; physicalVM setup precedes original actor clock.',
        rows=[{k:r[k] for k in ['task','arm','name','endpoint']}for r in rows])
    Path(manifest['registration']).write_text(json.dumps(registration,indent=2)+'\n')
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(manifest=str(SOURCE/'driver-manifest.json'),cells=len(rows),executed=False)))


if __name__=='__main__':main()
