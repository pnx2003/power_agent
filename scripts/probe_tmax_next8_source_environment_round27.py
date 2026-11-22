"""Review proposal only: new8 public native preparation, never actors/tests.

Materialize as scripts/probe_tmax_next8_source_environment_round27.py only
after root reviews this source/argv plan. It has not been executed.
"""
import argparse,asyncio,json,os,shlex
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger
from scripts import probe_tmax_training_environment as prep

ROOT=Path('/cpfs01/pnx/power_agent')
REVIEW=ROOT/'artifacts/tmax_next8_native_preparation_review_round27_20261012'
RECEIPT=ROOT/'artifacts/tmax_independent_next8_source_round27_20261012.json'

async def main(args):
    receipt=json.loads(RECEIPT.read_text())
    registry=json.loads((REVIEW/'reviewed_public_registry_plan.json').read_text())
    row=next(r for r in registry['rows'] if r['task']==args.task)
    assert args.task in receipt['names'] and Path(args.task_root).resolve()==Path(receipt['task_root']).resolve()
    task=Path(receipt['task_root'])/args.task
    original={str(p.relative_to(task/'environment')):p.read_bytes()
              for p in (task/'environment').rglob('*') if p.is_file()}
    common=ROOT/'data/tmax_executable_training_tasks_20261011/task_000000_c19dda5b/environment'
    df=(task/'environment/Dockerfile').read_bytes().splitlines(keepends=True)
    cdf=(common/'Dockerfile').read_bytes().splitlines(keepends=True)
    positions=[i for i,line in enumerate(df) if line.startswith(b'COPY _fixtures/')]
    cs=next(i for i,line in enumerate(cdf) if line.startswith(b'COPY _fixtures/'))
    prefix_equal=bool(positions) and b''.join(df[:positions[0]])==b''.join(cdf[:cs])
    base=task/'environment/base_install.sh'
    base_equal=base.exists() and base.read_bytes()==(common/'base_install.sh').read_bytes()
    common_route=prefix_equal and base_equal
    assert common_route==(row['route']=='exact_common_prefix')
    assert args.native_original_prefix_stage==args.retry_original_public_base==common_route
    assert bool(args.native_build_cache_record)==bool(args.public_setup_wheel_manifest)==common_route
    if not common_route:
        assert args.preserve_prepared_image and df[0]==b'FROM ubuntu:22.04\n'
    # Registration is local to this preparation process, never frozen files.
    prep.COMMON_BASE_TASKS.update(registry['COMMON_BASE_TASKS_additions'])
    prep.FIXTURE_COMMANDS.update(registry['FIXTURE_COMMANDS_additions'])
    prep.TASK_ROOT=Path(args.task_root)
    prep.RUN_OVERRIDES.update(native_image_cache=Path(args.native_cache_directory))
    if common_route:
        prep.RUN_OVERRIDES.update(native_build_cache_record=Path(args.native_build_cache_record),native_original_prefix_stage=True)
    if args.preserve_prepared_image:prep.RUN_OVERRIDES['preserve_prepared_image']=True
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in prep.PROXY_NAMES:os.environ.pop(key,None)
    logger.remove();logger.disable('agentbay')
    # Keep probe()'s expected manifest path valid, under unique new labels.
    output=ROOT/'artifacts'/('tmax_training_environment_probe_'+args.run_label+'_20261011.json')
    if output.exists():raise RuntimeError('Preparation already claimed; do not repeat automatically')
    manifest=dict(started_at=prep.utc(),pid=os.getpid(),phase='running',tasks={},
        source=str(RECEIPT),task_root=receipt['task_root'],selection=receipt['selection'],
        fixed_independent_next8_names=receipt['names'],frozen_splits={args.task:'independent_next8_validation'},
        original_source_index=row['source_index'],fit_allowed=False,model_calls=0,actor_calls=0,
        hidden_verifier_read_or_uploaded=False,benchmark_accuracy_claim=False,
        resource_enforcement='Original1CPU/2048MiB Docker limits plus actual HostConfig/kernel cgroup gate',
        independent_actor_gate='Closed: preparation only; separate frozen selector and original guide/protocol admission required')
    def save():output.write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    await prep.probe(args.task,manifest,save,args.run_label,False,args.public_setup_wheel_manifest,args.retry_original_public_base,None)
    assert original=={str(p.relative_to(task/'environment')):p.read_bytes()
                     for p in (task/'environment').rglob('*') if p.is_file()}
    actual=manifest['tasks'][args.task]
    actual['original_public_environment_bytes_unchanged']=True
    preparation_complete=bool(actual.get('passed') and actual.get('cleanup_complete'))
    actual['preparation_complete_including_cleanup']=preparation_complete
    record_path=Path(args.native_cache_directory)/(args.task+'.json')
    if record_path.exists():
        cache=json.loads(record_path.read_text())
        cache.update(source_receipt=str(RECEIPT),original_source_index=row['source_index'],
            independent_validation_cohort=True,fit_allowed=False,actor_admitted=False,
            original_public_environment_bytes_unchanged=True,
            declared_public_python_dependencies_complete=preparation_complete,
            native_task_canary_passed=preparation_complete,task_environment_ready=preparation_complete,
            preparation_cleanup_complete=bool(actual.get('cleanup_complete')),
            native_preparation_manifest=str(output))
        record_path.write_text(json.dumps(cache,indent=2)+'\n')
    manifest.update(phase='finished',ended_at=prep.utc());save()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('task','run-label','task-root','native-cache-directory'):p.add_argument('--'+name,required=True)
    p.add_argument('--native-build-cache-record');p.add_argument('--public-setup-wheel-manifest')
    for name in ('native-original-prefix-stage','retry-original-public-base','preserve-prepared-image'):p.add_argument('--'+name,action='store_true')
    asyncio.run(main(p.parse_args()))

