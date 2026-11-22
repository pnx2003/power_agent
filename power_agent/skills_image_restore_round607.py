"""Restore a prepared task image from a resumable complete archive before Docker reads it."""
import json,shlex,time
from pathlib import Path

def restore(base,session,task,cached):
    folder=base.D/'image_restore607';folder.mkdir(exist_ok=True)
    remote='/tmp/skills-image-restore607-'+task
    image=shlex.quote(cached['image']);url=shlex.quote(cached['asset_url']);size=int(cached['bytes'])
    script="""#!/bin/bash
set -eu
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
root=REMOTE
mkdir -p "$root"
exec 9>"$root/lock"
flock -n 9 || exit 0
phase() {
 printf '{"phase":"%s","at":%s}\n' "$1" "$(date +%s)" > "$root/status.tmp"
 mv "$root/status.tmp" "$root/status.json"
}
trap 'pnx_restore_rc=$?; if test "$pnx_restore_rc" != 0; then phase failed; fi' EXIT
if sudo docker image inspect IMAGE >/dev/null 2>&1; then phase ready; exit 0; fi
phase downloading
pnx_restore_deadline=$((SECONDS + 28800))
while test "$SECONDS" -lt "$pnx_restore_deadline"; do
 pnx_restore_bytes=$(stat -c %s "$root/image.part" 2>/dev/null || echo 0)
 if test "$pnx_restore_bytes" = SIZE; then break; fi
 if test -f "$root/image.sdk608.part" && test "$(( $(date +%s) - $(stat -c %Y "$root/image.sdk608.part") ))" -lt 180; then sleep 5; continue; fi
 if test "$pnx_restore_bytes" -gt SIZE; then rm -f "$root/image.part"; fi
 curl -fLsS --connect-timeout 10 --max-time 120 --continue-at - --retry 0 \
   --proxy http://127.0.0.1:18831 URL -o "$root/image.part" || true
 sleep 1
done
test "$(stat -c %s "$root/image.part")" = SIZE
phase validating
gzip -t "$root/image.part"
phase importing
sudo docker load --input "$root/image.part" >"$root/docker-load.log" 2>&1
sudo docker image inspect IMAGE >/dev/null
rm -f "$root/image.part"
phase ready
""".replace('REMOTE',shlex.quote(remote)).replace('IMAGE',image).replace('URL',url).replace('SIZE',str(size))
    local=folder/(task+'.sh');local.write_text(script)
    base.upload(session,local,remote+'.sh')
    base.command(session,'nohup bash '+shlex.quote(remote+'.sh')+' >'+shlex.quote(remote+'.log')+' 2>&1 </dev/null & echo $!',timeout=15)
    started=time.monotonic();status={}
    while time.monotonic()-started<29400:
        try:
            probe='import json,os; p='+repr(remote)+'; d=json.load(open(p+"/status.json")) if os.path.exists(p+"/status.json") else {}; d["downloaded_bytes"]=os.path.getsize(p+"/image.part") if os.path.exists(p+"/image.part") else 0; print(json.dumps(d))'
            value=base.command(session,'python3 -c '+shlex.quote(probe),timeout=15)
            status=json.loads(value.strip())
            (folder/(task+'.json')).write_text(json.dumps(dict(status,at=time.time(),session_id=session.session_id,task=task,elapsed=time.monotonic()-started),indent=2))
            if status.get('phase')=='ready':return
            if status.get('phase')=='failed':raise RuntimeError('Prepared task image restoration failed; resumable archive retained: '+task)
        except (ValueError,TimeoutError):pass
        except RuntimeError as exc:
            if 'restoration failed' in str(exc):raise
        time.sleep(10)
    raise RuntimeError('Prepared image restoration still pending: '+task+' phase='+str(status.get('phase')))


def prepare_official(base,session,task):
    """Build the unchanged large environment before starting the official task clock."""
    folder=base.D/'image_restore607';folder.mkdir(exist_ok=True)
    image='local/skillsbench-prepared425-'+task+':latest'
    source=Path('/cpfs01/pnx/power_agent/scripts/skills_environment_prewarm_round425.py')
    base.upload(session,source,'/tmp/skillsbench-official/prewarm425.py')
    remote='/tmp/skills-env-prepare608-'+task
    code='''import json,subprocess,runpy,time
from pathlib import Path
root=Path(REMOTE);root.mkdir(exist_ok=True)
def phase(value):
 temp=root/'status.tmp';temp.write_text(json.dumps(dict(phase=value,at=time.time())));temp.replace(root/'status.json')
phase('building')
prepare=runpy.run_path('/tmp/skillsbench-official/prewarm425.py')['prewarm']
while True:
 ready=subprocess.run(['sudo','docker','image','inspect',IMAGE],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
 if ready:phase('ready');break
 result=prepare(Path(ENVIRONMENT))
 if result not in (0,75):phase('failed');break
 if result==75:time.sleep(10)
'''.replace('REMOTE',repr(remote)).replace('IMAGE',repr(image)).replace('ENVIRONMENT',repr('/tmp/skillsbench-official/tasks/'+task+'/environment'))
    local=folder/(task+'_prepare608.py');local.write_text(code)
    base.upload(session,local,remote+'.py')
    base.command(session,'nohup sudo python3 '+shlex.quote(remote+'.py')+' >'+shlex.quote(remote+'.log')+' 2>&1 </dev/null & echo $!',timeout=15)
    started=time.monotonic()
    while time.monotonic()-started<29400:
        value=base.command(session,'cat '+shlex.quote(remote+'/status.json')+' 2>/dev/null || echo "{}"',timeout=15)
        status=json.loads(value.strip())
        (folder/(task+'.json')).write_text(json.dumps(dict(status,at=time.time(),session_id=session.session_id,task=task,elapsed=time.monotonic()-started,preparation_outside_official_task_clock=True),indent=2))
        if status.get('phase')=='ready':return image
        if status.get('phase')=='failed':raise RuntimeError('Official environment prebuild failed: '+task)
        time.sleep(10)
    raise RuntimeError('Official environment prebuild still pending: '+task)
