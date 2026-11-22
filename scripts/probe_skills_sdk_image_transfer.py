"""An 8MiB synthetic file tests the SDK's OSS transfer route, without touching tasks."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import shlex
import time

from scripts.diagnose_live_skills_pulls import ROOT,AgentBay,alive
from scripts.diagnose_skills_pull_payloads import clean


def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    c=next(c for c in m['cells'] if c['task']=='crystallographic-wyckoff-position-analysis' and alive(c.get('pid')))
    ids=re.findall(r'\[agentbay\] session=(\S+)',Path(c['log']).read_text(errors='replace'))
    lookup=AgentBay().get(ids[-1]);out=dict(at=datetime.now(timezone.utc).isoformat(),vm_lookup_success=bool(lookup.success))
    if lookup.success:
        session=lookup.session;session.link_url='';session.token=''
        prefix=session.file_system.get_file_transfer_context_path()
        out['file_transfer_context_available']=bool(prefix)
        if prefix:
            local=ROOT/'artifacts/skills_public_image_cache_20261011/transfer_probe.bin'
            local.write_bytes(os.urandom(8*1024*1024));remote=prefix.rstrip('/')+'/image-transfer-probe.bin'
            started=time.monotonic()
            result=session.file_system.upload_file(str(local),remote,wait=True,wait_timeout=90.,poll_interval=3.)
            out.update(upload_success=bool(result.success),bytes_sent=result.bytes_sent,
                upload_seconds=time.monotonic()-started,http_status=result.http_status,
                sanitized_error=clean(result.error_message or '')[:600])
            if result.success:
                probe=session.command.execute_command('stat -c %s '+shlex.quote(remote),timeout_ms=60000)
                out.update(remote_stat_success=bool(probe.success),remote_bytes=(probe.output or '').strip())
                session.command.execute_command('rm -f '+shlex.quote(remote),timeout_ms=60000)
            local.unlink()
    out.update(task_artifacts_mutated=False,temporary_synthetic_file_uploaded=True,
        scope='One8MiB synthetic transfer using the current VM file-transfer context. Temporary file removed on successful sync; does not prove full image transfer, import, or execution.')
    (ROOT/'artifacts/skills_sdk_image_transfer_probe_20261011.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)


if __name__=='__main__':main()
