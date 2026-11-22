"""Import unchanged public image into the still-preparing canary; leave its pull alive."""
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shlex
import time

from scripts.diagnose_live_skills_pulls import ROOT,AgentBay,alive

OUTPUT=ROOT/'artifacts/skills_public_archive_import_canary_20261011.json'


def main(task='crystallographic-wyckoff-position-analysis',output=OUTPUT):
    source=json.loads((ROOT/'artifacts/skills_public_image_archive_20261011.json').read_text())
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    c=next(c for c in m['cells'] if c['task']==task and alive(c.get('pid')))
    ids=re.findall(r'\[agentbay\] session=(\S+)',Path(c['log']).read_text(errors='replace'))
    lookup=AgentBay().get(ids[-1]);out=dict(at=datetime.now(timezone.utc).isoformat(),task=c['task'],job=c['job'],vm_lookup_success=bool(lookup.success),source_archive=source['archive'],original_image=source['image'])
    def save():output.write_text(json.dumps(out,indent=2)+'\n')
    if not lookup.success:save();return
    session=lookup.session;session.link_url='';session.token='';image=source['image']
    driver=session.command.execute_command("sudo docker info --format '{{.Driver}}'",timeout_ms=60000)
    out['storage_driver']=(driver.output or '').strip()
    live=session.command.execute_command("sudo docker ps --format '{{.Names}}'",timeout_ms=60000)
    if not live.success or 'harbor-' in (live.output or ''):
        out['status']='skipped_existing_container_or_unconfirmed_vm';save();return
    prefix=session.file_system.get_file_transfer_context_path();remote=prefix.rstrip('/')+'/crystallographic-image.tar.gz'
    session.file_system._ensure_file_transfer()._http_timeout=300.
    started=time.monotonic();upload=session.file_system.upload_file(source['archive'],remote,wait=True,wait_timeout=180.,poll_interval=3.)
    out.update(upload_success=bool(upload.success),bytes_sent=upload.bytes_sent,upload_seconds=time.monotonic()-started)
    save()
    if not upload.success:return
    loadlog='/tmp/v83_public_image_load.log';rc='/tmp/v83_public_image_load.rc'
    script='sudo docker load --input '+shlex.quote(remote)+' > '+loadlog+' 2>&1\necho $? > '+rc
    start=session.command.execute_command('setsid sh -c '+shlex.quote(script)+' >/dev/null 2>&1 &',timeout_ms=60000)
    out.update(load_launch_success=bool(start.success),status='loading_public_archive');save()
    if not start.success:return
    deadline=time.monotonic()+600
    while time.monotonic()<deadline:
        read=session.command.execute_command('cat '+rc+' 2>/dev/null || true',timeout_ms=60000)
        code=(read.output or '').strip()
        if read.success and code.isdigit():break
        time.sleep(5)
    else:
        out.update(status='import_observation_expired',load_process_not_restarted=True);save();return
    out['docker_load_exit_code']=int(code)
    inspect=session.command.execute_command('sudo docker image inspect '+shlex.quote(image)+
        ' >/dev/null 2>&1 && echo IMAGE_PRESENT',timeout_ms=60000)
    out['image_present']=bool(inspect.success and 'IMAGE_PRESENT' in (inspect.output or ''))
    if code=='0' and out['image_present']:
        probe=session.command.execute_command('sudo docker run --rm --entrypoint /bin/sh '+shlex.quote(image)+
            ' -c '+shlex.quote('python3 -c \'print("PUBLIC_IMAGE_CONTAINER_READY")\''),timeout_ms=60000)
        out['isolated_container_probe_passed']=bool(probe.success and 'PUBLIC_IMAGE_CONTAINER_READY' in (probe.output or ''))
        session.command.execute_command('rm -f '+shlex.quote(remote),timeout_ms=60000)
    out.update(status='native_import_verified' if out.get('isolated_container_probe_passed') else 'native_import_failed',
        actor_task_artifacts_modified=False,pull_process_stopped=False,pull_exit_marker_modified=False,
        scope='Only official public image imported via SDK OSS. Original task container not running at entry. Isolated Python container removed; original pull remains under its existing controller. No verifier or score output modified.')
    save();print(json.dumps(out),flush=True)


if __name__=='__main__':main()
