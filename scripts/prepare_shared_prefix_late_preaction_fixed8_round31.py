"""Freeze the original eight Q36 tasks and concrete late-action configurations."""
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

from harbor.models.trial.config import TrialConfig

ROOT=Path('/cpfs01/pnx/power_agent')
ORIGINAL=ROOT/'artifacts/single_tail_q36_source_round26_20261012'
NATIVE=ROOT/'artifacts/shared_prefix_late_preaction_source_fixedclock_v2_round31_20261012'
SOURCE=ROOT/'artifacts/shared_prefix_late_preaction_actor_source_round31_20261012'
CONFIGS=ROOT/'artifacts/shared_prefix_late_preaction_configs_round31_20261012'
TRIALS=ROOT/'artifacts/shared_prefix_late_preaction_trials_round31_20261012'


def differences(before,after,path=''):
    if isinstance(before,dict)and isinstance(after,dict):
        rows=[]
        for key in sorted(set(before)|set(after)):
            current=path+'.'+key if path else key
            if key not in before:rows.append(dict(path=current,old_absent=True,new=after[key]))
            elif key not in after:rows.append(dict(path=current,old=before[key],new_absent=True))
            else:rows.extend(differences(before[key],after[key],current))
        return rows
    return []if before==after else[dict(path=path,old=before,new=after)]


def main():
    if SOURCE.exists()or CONFIGS.exists():raise RuntimeError('Prepared fixed8 already exists; no overwritten source/config')
    shutil.copytree(NATIVE,SOURCE,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    additional=['power_agent/frozen_late_preaction_mh_round31.py','scripts/frozen_preact4_potential_client_round31.py',
        'scripts/late_preaction_fair_support_round31.py','scripts/run_shared_prefix_late_preaction_trial_round31.py',
        'scripts/prepare_shared_prefix_late_preaction_fixed8_round31.py']
    for name in additional:shutil.copyfile(ROOT/name,SOURCE/name)
    CONFIGS.mkdir();old=json.loads((ORIGINAL/'driver-manifest.json').read_text())
    originals=sorted([r for r in old['trials']if r['name'].startswith('single-tail-heldout-')and r['arm']=='full_guide'],
        key=lambda r:r['public_instruction_group'])
    if len(originals)!=8:raise RuntimeError('Use all original fixed8 guide tasks')
    rows=[]
    for original in originals:
        before=json.loads(Path(original['configuration']).read_text());after=copy.deepcopy(before)
        group=original['public_instruction_group'];name=f"shared-prefix-late-preaction-{original['task']}-q36-round31-20261012"
        after.update(trial_name=name,trials_dir=str(TRIALS))
        after['agent'].update(name='shared-prefix-late-preaction-local-mh',
            import_path='power_agent.frozen_late_preaction_mh_round31:FrozenLatePreActionMH')
        kwargs=after['agent']['kwargs']
        for key in ('selector_mode','protocol_seconds','scorer_token_reserve','selection_seed'):kwargs.pop(key,None)
        kwargs.update(experience_index_path=str(SOURCE/'data/compiled_experiences.json'),
            action_proposal_tokens=2048,action_proposal_timeout_sec=60.,action_score_timeout_sec=15.,
            mh_finishing_reserve_tokens=1024,mh_timeout_retries=0,
            scorer_socket='/tmp/power-agent-preaction4-potential-round31.sock',scorer_timeout_seconds=15.)
        assert kwargs['sampling_seed']==2026102691
        assert kwargs['api_base']==f"http://109.22.128.{153 if group%2==0 else 157}:18600/v1"
        TrialConfig.model_validate(after)
        path=CONFIGS/(name+'.json');path.write_text(json.dumps(after,indent=2)+'\n')
        row=copy.deepcopy(original)
        row.update(name=name,arm='late_preaction_mh_once',configuration=str(path),
            reserved_slots=1,task_weight=.125,labels_already_seen_exploratory=True,
            original_base_configuration=original['configuration'],original_base_trial=original['name'],
            configuration_differences=differences(before,after))
        row['public_task_input_snapshot']=str(SOURCE/'task_public_inputs'/row['task'])
        rows.append(row)
    manifest=dict(source_snapshot=str(SOURCE),original_Q36_source_snapshot=str(ORIGINAL),
        native_source_snapshot=str(NATIVE),required_native_canary=str(ROOT/'artifacts/round31_shared_prefix_late_preaction_native_c19_fixedclock_20261012/report.json'),
        frozen_guide=str(SOURCE/'data/compiled_experiences.json'),
        scorer_service_manifest=str(ROOT/'artifacts/preaction4_potential_service_round31_20261012/manifest.json'),
        scorer_request_ledger=str(ROOT/'artifacts/preaction4_potential_service_round31_20261012/requests.jsonl'),
        trials=rows,labels_already_seen_exploratory=True,
        new_base_actor_trials=0,future_independent_next8_unchanged=True,actor_launch_authorized=False)
    (SOURCE/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Endpoint is per-row. A single driver must not accidentally reserve the
    # wrong host while using that row's original served-model endpoint.
    backend=[p for folder in('power_agent','research')for p in(ORIGINAL/folder).rglob('*.py')]
    assert len(backend)==77 and all(p.read_bytes()==(SOURCE/p.relative_to(ORIGINAL)).read_bytes()for p in backend)
    proof=dict(at=datetime.now(timezone.utc).isoformat(),phase='prepared_not_launched',
        actor_GPU_API_VM_calls=0,new_trials=8,reused_existing_base_trials=8,
        fixed_membership=[r['task']for r in rows],configuration_schema_passed=8,
        original77_backends_byte_equal=True,core_adapter_same_as_corrected_native=True,
        original_guide_byte_equal=(SOURCE/'data/compiled_experiences.json').read_bytes()==(ORIGINAL/'data/compiled_experiences.json').read_bytes(),
        physical_child_profiles=2,concurrent_model_requests_per_driver=1,endpoint_reserved_slots=1,
        endpoint_rule='Original groups8,10,12,14 on153; groups9,11,13,15 on157; shared cap4 each',
        protected_prefix='Original guide/source/temp/seed2026102691 through3 public native turns',
        method='One fourth preaction independent MH, kappa1, cap2048, finishing reserve1024, no candidate tools',
        source_snapshot=str(SOURCE),manifest=str(SOURCE/'driver-manifest.json'),configuration_directory=str(CONFIGS),
        corrected_native_pending=True,service_pending=True,source_rank_transfer_unproved=True,
        actor_launch_authorized=False,rows=rows)
    target=ROOT/'artifacts/shared_prefix_late_preaction_fixed8_preparation_round31_20261012.json'
    target.write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(target),configs=8,original77_equal=True,actor_launches=0)))


if __name__=='__main__':main()
