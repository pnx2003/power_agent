"""One infrastructure refill per unscored session loss, after publication validation."""
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path('/cpfs01/pnx/power_agent')
ORIGINAL = ROOT / 'artifacts/v83_long_reply_launch_20261011.json'
SKILLS = ROOT / 'artifacts/v83_skillsbench_launch_20261011.json'
MANIFEST = ROOT / 'artifacts/tb83_publication_refill_queue_20261011.json'
READY = ROOT / 'artifacts/tb83_publication_fix_readiness_20261011.json'
RUNNER = ROOT / 'scripts/run_tb21_v78_diagnostics.sh'
TASKS = ('path-tracing', 'make-mips-interpreter', 'winning-avg-corewars', 'path-tracing-reverse')


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def alive(pid):
    path = Path(f'/proc/{pid}/cmdline') if pid else None
    return bool(path and path.exists() and b'run_tb21_v78_diagnostics' in path.read_bytes())


def actor_slots(cell):
    cfg = json.loads(Path(cell['config']).read_text())
    limit = cfg['agents'][0].get('n_concurrent')
    return min(cfg['n_concurrent_trials'], limit) if limit is not None else cfg['n_concurrent_trials']


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    original = json.loads(ORIGINAL.read_text())
    cells = []
    for task in TASKS:
        old = next(c for c in original['cells'] if c['benchmark'] == 'tb21' and task in c['tasks'])
        paths = list(Path(old['job']).glob(f'{task}__*/result.json'))
        assert len(paths) == 1
        result = json.loads(paths[0].read_text())
        assert result['exception_info'] is not None and result.get('verifier_result') is None
        name = f'tb21-v83-{task}-publication-refill1-remote{old["host"]}-20261011'
        cells.append(dict(benchmark='tb21_v83_long_reply_infrastructure', host=old['host'],
                          seed=old['seed'], tasks=[task], slots=1, original_config=old['config'],
                          old_result=str(paths[0]), config=str(ROOT / 'artifacts' / (name + '.json')),
                          job=str(ROOT / 'jobs' / name), log=str(ROOT / 'logs' / (name + '.log')),
                          pid=None, status='waiting_publication_validation'))
    manifest = dict(created_at=now(), pid=os.getpid(), phase='waiting_publication_validation',
                    readiness=str(READY), max_original_slots_per_host=4, automatic_actor_retries=0,
                    original_actor_policy_and_caps_changed=False, old_costs_retained=True, cells=cells)
    save(MANIFEST, manifest)
    return manifest


def main():
    manifest = prepare()
    manifest['pid'] = os.getpid()
    save(MANIFEST, manifest)
    while any(c['pid'] is None for c in manifest['cells']):
        if not READY.exists() or not (ready := json.loads(READY.read_text())).get('passed'):
            time.sleep(60)
            continue
        source = Path(ready['source_snapshot'])
        manifest['source_snapshot'] = str(source)
        manifest['validation_artifact'] = ready['validation_artifact']
        manifest['phase'] = 'waiting_host_capacity'
        original = json.loads(ORIGINAL.read_text())
        skills = json.loads(SKILLS.read_text()) if SKILLS.exists() else {'cells': []}
        for cell in manifest['cells']:
            if cell['pid'] is not None:
                continue
            occupied = sum(actor_slots(c) for c in original['cells'] + skills['cells']
                           if c['host'] == cell['host'] and alive(c.get('pid')))
            if occupied + cell['slots'] > 4:
                continue
            cfg = json.loads(Path(cell['original_config']).read_text())
            cfg['job_name'] = Path(cell['job']).name
            cfg['datasets'][0]['task_names'] = cell['tasks']
            cfg['n_concurrent_trials'] = 1
            cfg['agents'][0]['concurrency_group'] = cfg['job_name']
            cfg['agents'][0]['import_path'] = ready['agent_import_path']
            cfg['agents'][0]['kwargs']['experience_index_path'] = str(source / 'compiled_training_experience.json')
            from harbor.models.job.config import JobConfig
            JobConfig.model_validate(cfg)
            save(Path(cell['config']), cfg)
            with Path(cell['log']).open('ab') as out:
                proc = subprocess.Popen(['bash', str(RUNNER), '--config-plan', cell['config'], '--run'],
                                        cwd=ROOT, env=dict(os.environ, V78_SOURCE_SNAPSHOT=str(source)),
                                        stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            cell.update(pid=proc.pid, status='launched', launched_at=now(), source_snapshot=str(source))
            original['cells'].append(dict(cell))
            save(ORIGINAL, original)
            save(MANIFEST, manifest)
        save(MANIFEST, manifest)
        if any(c['pid'] is None for c in manifest['cells']):
            time.sleep(60)
    manifest['phase'] = 'all_refills_launched_once'
    save(MANIFEST, manifest)


if __name__ == '__main__':
    main()
