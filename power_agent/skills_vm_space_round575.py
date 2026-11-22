"""Keep reused Skills VMs writable while retaining the current task and its results."""
import json
import shlex


def cleanup_script(pending, keep_tasks=()):
    return 'pending='+repr(list(pending))+'\nkeep_tasks='+repr(list(keep_tasks))+'\n'+'''import json,shutil,subprocess
GB=1024**3
def docker(*args):
    return subprocess.run(['sudo','docker',*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
before=shutil.disk_usage('/').free
removed=[]
if before<20*GB:
    # Docker retains in-use build records and image layers.
    docker('builder','prune','-af')
    images=docker('image','ls','--format','{{.Repository}}:{{.Tag}}').stdout.splitlines()
    protected=set(docker('ps','--format','{{.Image}}').stdout.splitlines())
    def task_for(image):
        for prefix in ('local/skillsbench-prepared425-','local/skillsbench-'):
            if image.startswith(prefix):return image[len(prefix):].rsplit(':',1)[0]
        return None
    candidates=[i for i in dict.fromkeys(images) if task_for(i) is not None and task_for(i) not in keep_tasks and i not in protected]
    candidates.sort(key=lambda image:task_for(image) in pending)
    for image in candidates:
        if shutil.disk_usage('/').free>=20*GB:break
        result=docker('image','rm',image)
        if result.returncode==0:removed.append(image)
after=shutil.disk_usage('/').free
# Verify actual writes, including on a previously full filesystem.
from pathlib import Path
probe=Path('/tmp/skillsbench-space-check575')
probe.write_text('ok');probe.unlink()
print(json.dumps(dict(free_before=before,free_after=after,removed_images=removed,writable=True)))
if after<4*GB:raise RuntimeError('Skills VM has less than 4 GiB free after cache collection')
'''


def ensure_space(session, command, rows):
    pending=[r['task'] for r in rows if not r.get('valid')]
    keep=[r['task'] for r in rows if r.get('phase')=='running']
    return command(session,'python3 -c '+shlex.quote(cleanup_script(pending,keep)),timeout=600)
