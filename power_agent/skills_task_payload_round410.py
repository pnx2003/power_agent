"""Distribute the unchanged frozen task payload one task at a time."""
from contextlib import ExitStack
import fcntl,json,os,tarfile
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
CACHE=ROOT/'artifacts/skills_task_payloads_round410'


def bundle_directory(archive):
    archive=Path(archive).resolve();stat=archive.stat()
    # Filesystem identity for immutable local assets; no content digest needed.
    key=f'{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}'
    directory=CACHE/key;directory.mkdir(parents=True,exist_ok=True)
    with (directory/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (directory/'ready.json').exists():
            writers={};members={}
            with ExitStack() as stack,tarfile.open(archive,'r|gz') as source:
                for member in source:
                    parts=Path(member.name).parts
                    if len(parts)<2 or parts[0]!='tasks':continue
                    task=parts[1]
                    if task not in writers:
                        writers[task]=stack.enter_context(tarfile.open(directory/(task+'.partial'),'w:gz'))
                        members[task]=0
                    stream=source.extractfile(member) if member.isfile() else None
                    writers[task].addfile(member,stream);members[task]+=1
            for task in writers:(directory/(task+'.partial')).replace(directory/(task+'.tar.gz'))
            (directory/'ready.json').write_text(json.dumps(dict(source=str(archive),members=members),indent=2))
    return directory


def uses_task_payloads(archive):
    return os.environ.get('SKILLSBENCH_ON_DEMAND_TASKS')=='1' and Path(archive).stat().st_size>8*1024*1024


def prepare_task(base,session,row):
    archive=Path(os.environ.get('SKILLSBENCH_TASK_ARCHIVE',str(base.D/'tasks.tar.gz')))
    if not uses_task_payloads(archive):return
    # Reused workers filled their disks with BuildKit cache in round508.
    # Collect unused build cache between tasks while retaining task images.
    free=base.command(session, "df -Pk / | tail -1 | awk '{print $4}'",timeout=15).strip()
    if int(free.splitlines()[-1]) < 12*1024*1024:
        base.command(session,'sudo docker builder prune -af >/tmp/skillsbench-build-cache-cleanup.log 2>&1',timeout=180)
    directory=bundle_directory(archive);payload=directory/(row['task']+'.tar.gz')
    remote='/tmp/skillsbench-task-'+row['task']+'.tar.gz'
    base.upload(session,payload,remote,asset_url='http://skillsbench-runtime.local/task-payloads/'+directory.name+'/'+payload.name)
    base.command(session,'tar -xzf '+remote+' -C /tmp/skillsbench-official',timeout=60)
    override=base.D/'environment_overrides_round320/tasks'/row['task']/'environment/Dockerfile'
    if override.exists():session.file_system.write_file('/tmp/skillsbench-official/tasks/'+row['task']+'/environment/Dockerfile',override.read_text())
    base.upload(session,ROOT/'scripts/skills_build_transports_round398.py','/tmp/skills-build-transports-round398.py')
    base.command(session,'sudo python3 /tmp/skills-build-transports-round398.py',timeout=60)
