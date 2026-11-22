"""One original-image, zero-model native volume-transaction proof.

Default preparation performs only a local tar/restore/data/metadata probe. The
explicit --launch path allocates at most one original AgentBay VM and never
constructs an actor, sends model requests, or uploads/runs official tests.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from research.agents.public_prefix_branch_smc_20260830 import AgentBayBranchEnvironmentView
from power_agent.artifact_session import ArtifactTmuxSession
from power_agent.suricata_volume_transaction_prototype import (
    SuricataVolumeTransactionPrototype, COMPARE_TREES, RESOURCE_FIELDS)

NAME='suricata-volume-transaction-native-20261012'
SESSION='suricata-vtx-proof'
MARKER='.suricata-vtx-selected-public-marker'


def local_probe():
    with tempfile.TemporaryDirectory(prefix='suricata-vtx-local-') as tmp:
        root=Path(tmp); a=root/'a';b=root/'b';a.mkdir();b.mkdir()
        (a/'payload').write_bytes(b'volume\x00data\xff');(a/'payload').chmod(0o640)
        os.link(a/'payload',a/'hardlink');(a/'symlink').symlink_to('payload')
        os.setxattr(a/'payload','user.suricata-proof',b'fixture')
        with (a/'sparse').open('wb') as out: out.seek(1048576);out.write(b'end')
        archive=root/'volume.tar'
        subprocess.run(['tar','--format=pax','--pax-option=delete=atime,delete=ctime',
            '--numeric-owner','--acls','--xattrs','--xattrs-include=*','--selinux','--sparse',
            '-cpf',str(archive),'-C',str(a),'.'],check=True,capture_output=True)
        subprocess.run(['tar','--numeric-owner','--same-owner','--same-permissions','--acls',
            '--xattrs','--xattrs-include=*','--selinux','--sparse','-xpf',str(archive),'-C',str(b)],
            check=True,capture_output=True)
        check=subprocess.run([sys.executable,'-c',COMPARE_TREES,str(a),str(b)],
                             check=True,capture_output=True,text=True)
        result=json.loads(check.stdout)
        (b/'payload').write_bytes(b'changed')
        changed=subprocess.run([sys.executable,'-c',COMPARE_TREES,str(a),str(b)],
                               capture_output=True,text=True)
        assert changed.returncode==1 and not json.loads(changed.stdout)['equal']
        return dict(equal_clone=result,changed_data_rejected=True,VM_calls=0,model_calls=0)


async def main(args):
    for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
        os.environ.pop(key,None)
    logger.remove();logger.disable('agentbay')
    out=ROOT/'artifacts'/NAME;out.mkdir(exist_ok=True)
    if args.launch and (out/'VM_launch_once.json').exists():
        raise RuntimeError('This proof already requested its one native VM; no automatic repeat')
    report=dict(at=datetime.now(timezone.utc).isoformat(),phase='local_preflight',passed=False,
        model_calls=0,actor_calls=0,official_tests_uploaded_or_run=False,benchmark_reward_claim=False,
        launch_requested=args.launch,new_VM_calls=0,local_probe=local_probe(),source=str(Path(__file__).resolve()))
    target=out/('report.json' if args.launch else 'prepare_report.json')
    def phase(name):
        report['phase']=name;report.setdefault('stages',[]).append(dict(phase=name,at=datetime.now(timezone.utc).isoformat()))
        target.write_text(json.dumps(report,indent=2)+'\n')
    phase('local_preflight_passed')
    if not args.launch:
        print(json.dumps(dict(report=str(target),preparation_passed=True,VM_calls=0)));return
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
        os.environ.pop(key,None)
    manifest=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in manifest['cells'] if c['task']=='suricata-custom-exfil')
    cfg=json.loads(Path(cell['config']).read_text())
    task=Task(ROOT/'artifacts/v83_skillsbench_tasks_20261011/suricata-custom-exfil')
    original_sources={p:p.read_bytes() for p in (task.paths.environment_dir/'Dockerfile',
                      task.paths.task_dir/'task.toml')}
    cache=Path(cfg['environment']['kwargs']['image_archive_cache'])/'suricata-custom-exfil-v1.1'
    cached=json.loads((cache/'archive.json').read_text())
    assert Path(cached['archive']).is_file() and cached['original_image_config_preserved']
    expected=json.loads((cache/'config.json').read_text())['config']
    report.update(original_task_resources=dict(cpus=task.config.environment.cpus,
        memory_mb=task.config.environment.memory_mb,storage_mb=task.config.environment.storage_mb),
        original_actor_timeout_seconds=cell['agent_timeout_sec'],original_verifier_timeout_seconds=cell['verifier_timeout_sec'],
        existing_unchanged_public_image_cache=str(cache),no_archive_download_fallback=True,
        original_native_MH_checkpoint_admission=False,
        remaining_actor_integration='ArtifactMCMCPower._save_checkpoint/_fork_checkpoint/_collect_checkpoints must use mounted-volume snapshots before any original actor rerun.')
    paths=TrialPaths(out/'native_trial');paths.mkdir()
    created_at=None
    class Observed(SuricataVolumeTransactionPrototype):
        def _prepare_archive(self,image):
            if image!=task.config.environment.docker_image:
                raise RuntimeError('Only existing original public image is permitted')
            return cached
        async def _create_session_with_backoff(self):
            nonlocal created_at
            session=await super()._create_session_with_backoff()
            report['native_VM_id']=session.session_id;report['new_VM_calls']=1
            created_at=time.monotonic();phase('original_native_VM_allocated')
            return session
        async def _pull_image(self,image):
            phase('loading_existing_original_public_archive')
            await super()._pull_image(image)
            phase('original_public_archive_loaded')
        async def _run_container(self,image):
            data=json.loads(await self._checked('sudo docker image inspect --format '+
                 shlex.quote('{{json .Config}}')+' '+shlex.quote(image),30))
            report['original_command_config_preserved']=all(data.get(k)==expected.get(k)
                for k in ('Cmd','Entrypoint','WorkingDir','Volumes'))
            assert report['original_command_config_preserved']
            phase('starting_original_CMD_and_DNF_Harbor_tools')
            await super()._run_container(image)
    kwargs=dict(cfg['environment']['kwargs']);kwargs['session_create_max_attempts']=1
    env=Observed(environment_dir=task.paths.environment_dir,environment_name=NAME,
        session_id=NAME,trial_paths=paths,task_env_config=task.config.environment,**kwargs)
    checkpoint=out/'source_checkpoint';checkpoint.mkdir(exist_ok=True)
    for source in [Path(__file__).resolve(),ROOT/'power_agent/suricata_volume_transaction_prototype.py',
                   ROOT/'power_agent/skillsbench_suricata_dnf_environment.py',
                   Path('/cpfs01/pnx/terminal-bench-2-1/pnx/agentbay_env.py')]:
        shutil.copyfile(source,checkpoint/source.name)
    report['source_checkpoint']=str(checkpoint)
    (out/'VM_launch_once.json').write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),
         maximum_new_VM=1,session_create_max_attempts=1,source=str(Path(__file__).resolve())))+'\n')
    transaction_started=None
    async def inspect(container):
        data=json.loads(await env._checked('sudo docker inspect '+shlex.quote(container),30))[0]
        return dict(paused=data['State']['Paused'],running=data['State']['Running'],
            profile={k:data['HostConfig'].get(k) for k in RESOURCE_FIELDS},
            destinations=sorted(m['Destination'] for m in data['Mounts']))
    async def vm_profile():
        code="""import json,os
mem=dict((x.split(':',1)[0],int(x.split(':',1)[1].strip().split()[0])) for x in open('/proc/meminfo'))
print(json.dumps(dict(online_cpus=os.cpu_count(),memory_total_kb=mem['MemTotal'],memory_available_kb=mem['MemAvailable'])))"""
        return json.loads(await env._checked('python3 -c '+shlex.quote(code),30))
    async def inventory():
        names=(await env._checked('sudo docker ps -a --format '+shlex.quote('{{.Names}}'),30)).splitlines()
        volumes=(await env._checked('sudo docker volume ls --format '+shlex.quote('{{.Name}}'),30)).splitlines()
        dirs=(await env._checked('find /tmp -maxdepth 1 -type d -name '+shlex.quote('suricata-vtx-*'),30)).splitlines()
        return dict(containers=len(names),volumes=len(volumes),owned_volumes=len(env._owned_volumes),
                    snapshot_directories=len(dirs))
    async def new_session(environment):
        # Same original native ArtifactTmuxSession constructor in each slot.
        session=ArtifactTmuxSession(session_name=SESSION,environment=environment,
            logging_path=PurePosixPath('/logs/agent/suricata-vtx-proof.pane'),
            local_asciinema_recording_path=None,remote_asciinema_recording_path=None,cwd='/root')
        await session.start();await session.send_keys(['cd /root','Enter'],min_timeout_sec=.5)
        await session.get_incremental_output();return session
    async def markers(container):
        code=("import json\nfrom pathlib import Path\nroots="+repr(sorted(expected['Volumes']))+
              "\nname="+repr(MARKER)+"\nprint(json.dumps({str(p):(p/name).read_text() "
              "if (p/name).exists() else None for p in map(Path,roots)}))")
        return json.loads(await env._checked('sudo docker exec '+shlex.quote(container)+
             ' python3 -c '+shlex.quote(code),30))
    phase('native_start_requested')
    try:
        await env.start(force_build=False)
        phase('original_native_environment_ready')
        report['VM_profile_before']=await vm_profile();report['initial_parent']=await inspect(env._container_name)
        # Add only new public probe files, retaining all original files intact.
        fixture="""import os
from pathlib import Path
for root in map(Path,"""+repr(sorted(expected['Volumes']))+"""):
 p=root/'.suricata-vtx-public-fixture';p.mkdir()
 f=p/'payload';f.write_bytes(b'public-volume-proof\\x00\\xff');f.chmod(0o640);os.chown(f,65534,65534)
 os.link(f,p/'hardlink');(p/'symlink').symlink_to('payload');os.setxattr(f,'user.suricata-proof',b'fixture')
 with (p/'sparse').open('wb') as out: out.seek(1048576);out.write(b'end')
"""
        result=await env.exec('python3 -c '+shlex.quote(fixture),timeout_sec=30);assert result.return_code==0
        root_session=await new_session(env)
        transaction_started=time.monotonic()
        phase('initial_mount_aware_two_branch_transaction')
        branches=await env.create_branch_set(2,idle_tmux_session=SESSION)
        report['paused_parent']=await inspect(branches.base_container)
        report['child_profiles']=[await inspect(c) for c in branches.branch_containers]
        assert report['paused_parent']['paused']
        assert all(c['profile']==report['initial_parent']['profile'] for c in report['child_profiles'])
        report['initial_inventory']=await inventory()
        sessions=[]
        for i in range(2):
            view=AgentBayBranchEnvironmentView(env,branches,i)
            result=await view.exec('rm -rf /tmp/tmux-*',user='root',timeout_sec=30);assert result.return_code==0
            sessions.append(await new_session(view))
            await env.require_branch_shell_state_equivalent(branches,i,SESSION)
        report['both_native_shells_initially_equivalent']=True
        # Task tools execute through actual native tmux sessions, not docker exec.
        for index,session in enumerate(sessions):
            label='primary' if index==0 else 'secondary'
            command='export SURICATA_VTX_SELECTED='+label+'; '+ '; '.join(
                'printf '+label+' > '+shlex.quote(d+'/'+MARKER) for d in sorted(expected['Volumes']))
            await session.send_keys([command,'Enter'],min_timeout_sec=.5)
            await session.get_incremental_output()
            await env._wait_for_idle_tmux_tree(branches.branch_containers[index],SESSION,
                                               timeout_sec=env._branch_idle_wait_timeout_sec)
        report['sibling_markers']=[await markers(c) for c in branches.branch_containers]
        assert all(v=='primary' for v in report['sibling_markers'][0].values())
        assert all(v=='secondary' for v in report['sibling_markers'][1].values())
        # Host inspection reads the immutable paused parent's original volumes.
        parents=env._parent_volumes
        check="import json,sys\nfrom pathlib import Path\nprint(json.dumps([not (Path(x)/'"+MARKER+"').exists() for x in sys.argv[1:]]))"
        original_no_markers=json.loads(await env._checked('sudo python3 -c '+shlex.quote(check)+
                     ' '+' '.join(shlex.quote(p['source']) for p in parents),30))
        assert all(original_no_markers);report['paused_original_has_no_branch_markers']=True
        phase('promoting_selected_live_secondary')
        selected=sessions[1]
        await env.promote_branch(branches,1)
        selected.environment=env
        report['promoted_markers']=await markers(env._container_name)
        assert all(v=='secondary' for v in report['promoted_markers'].values())
        await selected.send_keys(['test "$SURICATA_VTX_SELECTED" = secondary && printf "VTX_LIVE_SESSION_CONTINUOUS\\n"','Enter'],min_timeout_sec=.5)
        pane=await selected.capture_pane()
        assert any(line.strip()=='VTX_LIVE_SESSION_CONTINUOUS' for line in pane.splitlines())
        report['selected_live_native_session_and_export_continuous']=True
        await env._wait_for_idle_tmux_tree(env._container_name,SESSION,timeout_sec=env._branch_idle_wait_timeout_sec)
        report['after_promotion_inventory']=await inventory()
        assert report['after_promotion_inventory']==dict(containers=1,volumes=4,owned_volumes=4,snapshot_directories=0)
        phase('second_stage_volume_snapshot_and_discard')
        second=await env.create_branch_set(2,idle_tmux_session=SESSION)
        report['second_stage_initial_markers']=[await markers(c) for c in second.branch_containers]
        assert all(all(v=='secondary' for v in row.values()) for row in report['second_stage_initial_markers'])
        result=await env.exec_in_branch(second,0,'printf discarded > '+shlex.quote('/etc/suricata/'+MARKER),timeout_sec=30)
        assert result.return_code==0
        await env.discard_branch_set(second)
        selected.environment=env
        assert all(v=='secondary' for v in (await markers(env._container_name)).values())
        final_parent=await inspect(env._container_name);assert not final_parent['paused']
        report['final_parent']=final_parent;report['second_stage_discard_preserves_selected_volume_state']=True
        await selected.send_keys(['test "$SURICATA_VTX_SELECTED" = secondary && printf "VTX_DISCARD_SESSION_CONTINUOUS\\n"','Enter'],min_timeout_sec=.5)
        pane=await selected.capture_pane();assert any(line.strip()=='VTX_DISCARD_SESSION_CONTINUOUS' for line in pane.splitlines())
        report['second_stage_discard_preserves_live_native_session']=True
        await selected.stop()
        report['transaction_elapsed_seconds']=time.monotonic()-transaction_started
        report['VM_profile_after']=await vm_profile()
        assert report['VM_profile_before']['online_cpus']==report['VM_profile_after']['online_cpus']
        assert report['VM_profile_before']['memory_total_kb']==report['VM_profile_after']['memory_total_kb']
        report['original_task_files_byte_equal']=all(p.read_bytes()==v for p,v in original_sources.items())
        assert report['original_task_files_byte_equal']
        # Explicitly verify all original public volume and writable-layer files
        # were included in the first snapshot via prototype comparisons. The
        # proof fixtures do not replace/delete any original task file.
        report['volume_events']=env.volume_events
        phase('transaction_proof_passed')
        report['passed']=True
    except BaseException as exc:
        report.update(error_type=type(exc).__name__,error_message=re.sub(r'https?://\S+','[network_endpoint]',str(exc))[-1500:])
        phase('native_proof_failed_no_automatic_retry')
    finally:
        try:
            if env._session:
                # Read back zero containers/volumes before original VM deletion.
                await env._complete_branch_cleanup(env._cleanup_owned_before_stop())
                report['before_VM_delete_inventory']=await inventory()
                report['all_owned_container_volume_snapshot_cleanup_complete']=(report['before_VM_delete_inventory']==dict(containers=0,volumes=0,owned_volumes=0,snapshot_directories=0))
        except BaseException as exc:
            report['cleanup_error_type']=type(exc).__name__;report['passed']=False
        finally:
            # Container was already removed by explicit proof cleanup; avoid
            # attempting to remove it a second time in the prototype pre-stop.
            env._container_name=None
            try:
                await env.stop(delete=True)
                report['VM_deleted']=env._session is None
            except BaseException as exc:
                report['VM_delete_error_type']=type(exc).__name__;report['VM_deleted']=False
        report['volume_events']=env.volume_events
        report['passed']=report['passed'] and report.get('all_owned_container_volume_snapshot_cleanup_complete',False) and report.get('VM_deleted',False)
        report['VM_elapsed_seconds']=time.monotonic()-created_at if created_at is not None else None
        report['actual_VM_invoice_USD']=None;report['VM_cost_not_assumed_zero']=True
        report['ended_at']=datetime.now(timezone.utc).isoformat()
        target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report.get(k) for k in ('phase','passed','native_VM_id','VM_deleted','VM_elapsed_seconds')}) ,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true')
    asyncio.run(main(parser.parse_args()))
