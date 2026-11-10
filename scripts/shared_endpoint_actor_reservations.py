"""Conservative process-owned actor slots shared by experiment controllers.

Reservations include preparation and cleanup time. A paired collector holds
two slots because both continuations share its owner process. This registry
does not interrupt live work or infer idleness from a log observation deadline.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
import uuid


REGISTRY = Path('/tmp/power_agent_actor_reservations_round348.json')
LOCK = REGISTRY.with_suffix('.lock')
CAP = 8
CAP_CONFIG=Path('/cpfs01/pnx/power_agent/artifacts/progress_confirmation_round375_20261025/supplement_priority_round381.json')
HOT_RELEASE_KINDS = {'tb21-native-request348','conditional-action364'}


def compact_releases(data):
    """Keep request history out of the admission lock's working document."""
    hot=[r for r in data['released'] if r['kind'] in HOT_RELEASE_KINDS]
    if len(hot)<=512:return
    archived=hot[:-256]
    archive=REGISTRY.with_name(REGISTRY.stem+'.released.jsonl')
    with archive.open('a') as stream:
        for row in archived:stream.write(json.dumps(row)+'\n')
    tokens={r['token'] for r in archived}
    data['released']=[r for r in data['released'] if r['token'] not in tokens]
    data['released_archive']=str(archive)
    data['archived_release_count']=data.get('archived_release_count',0)+len(archived)


def utc():
    return datetime.now(timezone.utc).isoformat()


def canonical_endpoint(api_base):
    url = urlsplit(api_base)
    if not url.hostname:
        raise ValueError('Actor endpoint requires a hostname')
    return f'{url.hostname.lower()}:{url.port or (443 if url.scheme == "https" else 80)}'


def endpoint_cap(endpoint):
    if CAP_CONFIG.exists():
        return int(json.loads(CAP_CONFIG.read_text()).get('endpoint_caps',{}).get(endpoint,CAP))
    return CAP


def process_live(pid):
    if not pid:
        return False
    path = Path(f'/proc/{int(pid)}/stat')
    try:
        # Process names may contain spaces or parentheses.
        return path.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def ready_pending_pairs(endpoint, registry=None):
    """Return proved native-ready unclaimed research owners for priority admission.

    Passing the already locked registry avoids reacquiring flock. The readiness
    reader supports both original and L8192 groups without reserving pending
    image builds or interrupting existing actors.
    """
    if endpoint not in ('109.22.128.153:18600', '109.22.128.157:18600'):
        return []
    from scripts.paired_ready_capacity_waiters import ready_waiters
    return [row for row in ready_waiters(registry) if row['endpoint'] == endpoint]


@contextmanager
def locked_registry():
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else dict(
            created_at=utc(), cap_per_endpoint=CAP, reservations=[], released=[])
        active = []
        for item in data['reservations']:
            if process_live(item['owner_pid']):
                active.append(item)
            else:
                data['released'].append(dict(item, released_at=utc(),
                                              reason='owner_process_proved_dead'))
        data['reservations'] = active
        try:
            yield data
        finally:
            compact_releases(data)
            data['updated_at'] = utc()
            temporary = REGISTRY.with_suffix('.tmp')
            temporary.write_text(json.dumps(data, indent=2) + '\n')
            temporary.replace(REGISTRY)
            fcntl.flock(lock, fcntl.LOCK_UN)


def acquire(api_base, slots, job, kind, owner_pid=None, require_idle=False):
    """Return reservation dict or None when full. Repeating one job is idempotent."""
    owner_pid = os.getpid() if owner_pid is None else int(owner_pid)
    endpoint = canonical_endpoint(api_base)
    cap=endpoint_cap(endpoint)
    if not process_live(owner_pid) or not 1 <= int(slots) <= cap:
        raise ValueError('Reservation needs a live owner and slots within the endpoint cap')
    with locked_registry() as data:
        if require_idle and any(r['endpoint']==endpoint and r['kind']!=kind for r in data['reservations']):
            return None
        existing = next((r for r in data['reservations'] if
                         r['endpoint'] == endpoint and r['job'] == str(job) and
                         r['kind'] == kind), None)
        if existing is not None:
            if existing['owner_pid'] != owner_pid or existing['slots'] != int(slots):
                raise ValueError('Existing job reservation has another owner/slot count; adopt its token')
            return dict(existing)
        used = sum(r['slots'] for r in data['reservations'] if r['endpoint'] == endpoint)
        if used + int(slots) > cap:
            return None
        if str(kind).startswith('tb21-'):
            pool = next((p for p in ('validation', 'full') if str(kind).endswith('-' + p)), None)
            if pool:
                pool_used = sum(r['slots'] for r in data['reservations']
                    if r['endpoint'] == endpoint and str(r['kind']).startswith('tb21-')
                    and str(r['kind']).endswith('-' + pool))
                if pool_used + int(slots) > 4:
                    return None
        if kind == 'skills' and ready_pending_pairs(endpoint, data):
            skills_used = sum(r['slots'] for r in data['reservations'] if r['endpoint'] == endpoint and r['kind'] == 'skills')
            if skills_used + int(slots) > 2:
                return None
        item = dict(token=uuid.uuid4().hex, endpoint=endpoint, api_base=api_base,
                    slots=int(slots), job=str(job), kind=kind,
                    owner_pid=owner_pid, acquired_at=utc())
        data['reservations'].append(item)
        return dict(item)


def adopt(token, owner_pid=None):
    """Transfer an already claimed slot to its actual child process."""
    owner_pid = os.getpid() if owner_pid is None else int(owner_pid)
    if not process_live(owner_pid):
        raise ValueError('Reservation adoption needs a live owner')
    with locked_registry() as data:
        item = next(r for r in data['reservations'] if r['token'] == token)
        item['previous_owner_pid'] = item['owner_pid']
        item['owner_pid'] = owner_pid
        item['adopted_at'] = utc()
        return dict(item)


def release(token, reason='terminal_and_cleanup_complete'):
    with locked_registry() as data:
        item = next((r for r in data['reservations'] if r['token'] == token), None)
        if item is not None:
            data['reservations'].remove(item)
            data['released'].append(dict(item, released_at=utc(), reason=reason))


def adopt_existing(api_base, slots, job, kind, owner_pid, evidence):
    """Inventory already-live jobs; record excess rather than hiding or stopping it."""
    endpoint = canonical_endpoint(api_base)
    if not process_live(owner_pid):
        return None
    with locked_registry() as data:
        existing = next((r for r in data['reservations'] if
                         r['endpoint'] == endpoint and r['job'] == str(job) and
                         r['kind'] == kind), None)
        if existing is not None:
            return dict(existing)
        item = dict(token=uuid.uuid4().hex, endpoint=endpoint, api_base=api_base,
                    slots=int(slots), job=str(job), kind=kind, owner_pid=int(owner_pid),
                    acquired_at=utc(), existing_live_job=True, evidence=evidence)
        data['reservations'].append(item)
        return dict(item)


def snapshot(include_released_history=True):
    with locked_registry() as data:
        compact_releases(data)
        result=json.loads(json.dumps(data))
        archive=result.get('released_archive')
        archive_bytes=Path(archive).stat().st_size if archive and include_released_history else 0
    if include_released_history and archive:
        with Path(archive).open('rb') as stream:content=stream.read(archive_bytes).decode('utf-8')
        historical=[json.loads(line) for line in content.splitlines() if line]
        result['released']=sorted(historical+result['released'],key=lambda r:r.get('released_at',''))
    return result
