"""Concrete separate freeze of 13 unstarted cells; optional infra refill separate."""
import copy
import json
import shutil
from datetime import datetime,timezone
from pathlib import Path
from scripts.shared_endpoint_actor_reservations import process_live

ROOT=Path('/cpfs01/pnx/power_agent')
BASE=ROOT/'artifacts/single_tail_fair_budget_source_round26_20261012'
NEW=ROOT/'artifacts/single_tail_Q35_transport_once_source_round27_20261012'
PLAN=ROOT/'artifacts/single_tail_Q35_transport_once_prepare_round27_20261012.json'
FAILED='single-tail-heldout-task_000005_162ed362-mh_other_kappa1-q35-round26-20261012'


def main():
    histories=[ROOT/'artifacts/single_tail_fair_budget_fixed24_queue_round26_20261012.json',
               ROOT/'artifacts/single_tail_q35_fixed24_once_continuation_round26_20261012.json']
    old,current=[json.loads(p.read_text())for p in histories]
    assert [old['pid'],current['pid']]==[861542,887540] and not any(process_live(q['pid'])for q in [old,current])
    latest={r['name']:r for r in old['rows']}
    latest.update({r['name']:r for r in current['rows']})
    assert len(latest)==24
    order=[r['name']for r in old['rows']]
    remaining=[latest[name]for name in order if latest[name]['phase']=='queued' and not latest[name].get('pid')]
    assert len(remaining)==13 and all(not Path(r['trial']).exists()for r in remaining)
    retained=[]
    for name in order:
        if name in {r['name']for r in remaining}:continue
        r=latest[name];outcome=Path(r['trial'])/'single-tail-outcome.json';o=json.loads(outcome.read_text())
        assert not process_live(r.get('pid')) and o['finished_at'] and o['cleanup_complete'] is True
        retained.append(dict(name=name,pid=r.get('pid'),outcome=str(outcome),finished_at=o['finished_at'],
                             cleanup_complete=True,raw_reward_preserved=True,costs_and_error_preserved=True))
    assert len(retained)==11
    proof_path=ROOT/'artifacts/single_tail_Q35_transport_once_offline_proof_round27_20261012.json'
    assert json.loads(proof_path.read_text())['passed'] and not NEW.exists() and not PLAN.exists()
    shutil.copytree(BASE,NEW)
    shutil.copyfile(ROOT/'scripts/single_tail_transport_once_adapter.py',NEW/'scripts/single_tail_transport_once_adapter.py')
    shutil.copyfile(ROOT/'scripts/queue_single_tail_Q35_transport_once.py',NEW/'scripts/queue_single_tail_Q35_transport_once.py')
    support=NEW/'scripts/single_tail_fair_budget_support.py'
    before=support.read_text()
    after=before.replace('from scripts.cache_tmax_native_training_images import import_native_image',
                        'from scripts.single_tail_transport_once_adapter import import_native_image_once as import_native_image')
    assert before!=after;support.write_text(after)
    driver=NEW/'scripts/run_single_tail_fair_budget_trial.py'
    text=driver.read_text().replace("SOURCE = ROOT / 'artifacts/single_tail_fair_budget_source_round26_20261012'",
                                   "SOURCE = ROOT / 'artifacts/single_tail_Q35_transport_once_source_round27_20261012'")
    driver.write_text(text)
    original_manifest=json.loads((BASE/'driver-manifest.json').read_text());manifest=copy.deepcopy(original_manifest)
    byname={r['name']:r for r in original_manifest['trials']}
    configs=NEW/'transport_configs';configs.mkdir()
    rows=[];items=[]
    for previous in remaining:
        item=copy.deepcopy(byname[previous['name']]);source=Path(item['configuration']);destination=configs/source.name
        shutil.copyfile(source,destination);assert destination.read_bytes()==source.read_bytes()
        item['configuration']=str(destination);items.append(item)
        r=copy.deepcopy(previous);r.update(configuration=str(destination),argv=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(driver),'--name',r['name'],'--launch'])
        rows.append(r)
    original_failed=copy.deepcopy(byname[FAILED]);original_config=json.loads(Path(original_failed['configuration']).read_text())
    refill_name=FAILED+'-transport-refill1';refill_config=copy.deepcopy(original_config);refill_config['trial_name']=refill_name
    refill_path=configs/(refill_name+'.json');refill_path.write_text(json.dumps(refill_config,indent=2)+'\n')
    optional=copy.deepcopy(original_failed);optional.update(name=refill_name,configuration=str(refill_path),
        canonical_original_cell_name=FAILED,optional_transport_infra_refill=True,launch_authorized=False)
    items.append(optional)
    amendment_path=NEW/'pre_model_transport_amendment.json'
    amendment=dict(frozen_at=datetime.now(timezone.utc).isoformat(),parent_source=str(BASE),stage='prepared_no_launch',
        exact_failure_origin=str(ROOT/'artifacts/q35_task162_image_upload_transport_diagnosis_round27_20261012.json'),
        change='SDK upload_file second invocation only if initial cached image PUT returns the exact saved SSL UNEXPECTED_EOF message; at most2 totalupload calls.',
        actor_policy_guide_rng_time_budget_controllers_unchanged=True,TLS_verification_unchanged=True,
        six_proxies_unset=True,original_cached_archive_unchanged=True,no_rebuild=True,
        ordinary_importer_checks_sync_and_docker_load_unchanged=True,offline_proof=str(proof_path),
        retries_after_actor_or_scorer_or_verifier_failure=False,SDK_exception_reported_bytes_not_physical=True,
        actor_calls=0,VM_calls=0,network_calls=0,actor_launch_authorized=False)
    amendment_path.write_text(json.dumps(amendment,indent=2)+'\n')
    manifest.update(at=amendment['frozen_at'],phase='prepared_thirteen_original_unstarted_plus_optional_refill_no_launch',
        source_snapshot=str(NEW),trials=items,transport_only_amendment=str(amendment_path),actor_launch_authorized=False)
    (NEW/'driver-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Exact byte parity for all prior actor/research policies; only transport
    # support import, driver bookkeeping SOURCE, adapter/queue are new.
    parity=[]
    for directory in ['power_agent','research']:
        for source in (BASE/directory).rglob('*.py'):
            target=NEW/source.relative_to(BASE)
            assert source.read_bytes()==target.read_bytes();parity.append(str(source.relative_to(BASE)))
    assert (BASE/'scripts/cache_tmax_native_training_images.py').read_bytes()==(NEW/'scripts/cache_tmax_native_training_images.py').read_bytes()
    scheduler=NEW/'scripts/queue_single_tail_Q35_transport_once.py'
    plan=dict(at=amendment['frozen_at'],phase='concrete_frozen_prepare_no_launch',role='Q35',source=str(NEW),
        rows=rows,remaining_count=13,remaining_names=[r['name']for r in rows],fixed24_names=order,canonical_cell_count=24,
        prior_histories=[str(p)for p in histories],prior_parents=[861542,887540],prior_parents_terminal=True,
        prior_started_terminal_clean=retained,prior_started_count=11,transport_amendment=str(amendment_path),
        original_policy_source_byte_equal_files=parity,all_thirteen_original_configuration_bytes_equal=True,
        optional_task162_refill=dict(name=refill_name,canonical_original_cell=FAILED,configuration=str(refill_path),
                argv=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(driver),'--name',refill_name,'--launch'],
                root_review_and_separate_launch_required=True,launched=False,max_fresh_refills=1,
                only_trial_name_changed=True,old_failed_raw_reward_null_and_zeroRPC_preserved=True),
        launch_argv_after_root_review=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',str(scheduler),'--launch'],
        observer_merge=dict(key='Original fixed24 canonical name, each arm/task cell once.',
                include_histories=[str(p)for p in histories]+[str(ROOT/'artifacts/single_tail_Q35_transport_once_queue_round27_20261012.json')],
                do_not_overwrite_old_attempts=True,optional_refill='Separate attempt/cost record linked to original failedcell, not a25th denominator; any effective-after-infra result requires explicit root-reviewed reporting amendment.',
                original_unknown_not_model_zero=True,root_existing_observer_unchanged_until_review=True),
        endpoint='http://109.22.128.161:18600/v1',shared_cap=4,method_slots=2,control_slots=1,
        preserve_native_ready_midpoint_priority=True,automatic_actor_retry=False,actor_launch_authorized=False,
        actor_calls=0,VM_calls=0,network_calls=0)
    PLAN.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(plan=str(PLAN),source=str(NEW),names=plan['remaining_names'],actor_policy_files=len(parity),argv=plan['launch_argv_after_root_review'])))


if __name__=='__main__':main()
