"""One infrastructure refill for confirmed lost sessions; old runners stay live."""
import json
import os
from pathlib import Path
import signal
import time
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.analyze_v68_results import result_metadata
from scripts.run_research_expanded_boundary import ROOT, MANIFEST, MARKER, save
from scripts.run_tb21_v79_sampling import alive

TB = ROOT/'artifacts/v83_long_reply_launch_20261011.json'
ADDITION = ROOT/'artifacts/v83_session_infrastructure_refills_20261011.json'


def main(specifications=((148, 'gcode-to-text'), (157, 'schemelike-metacircular-eval')), addition=ADDITION):
    if addition.exists():
        print(json.dumps(dict(queue=str(addition), status='already_recorded')))
        return
    tb = json.loads(TB.read_text())
    cells = [];linked = [];old_attempts = []
    for host, task in specifications:
        assert not any(c.get('benchmark')=='tb21_v83_long_reply_infrastructure' and task in c['tasks'] for c in tb['cells'])
        template = next(c for c in tb['cells'] if task in c['tasks'])
        candidates = list(Path(template['job']).glob(f'{task}__*/result.json'))
        r = max((result_metadata(path) for path in candidates), key=lambda r:r['finished_at'] or '')
        e = r['exception'] or {}
        assert e.get('exception_type') == 'AgentBayTransportError' and r['reward'] is None
        assert 'session deletion failed' in e.get('exception_message', '').lower() or '未找到有效Session' in e.get('exception_message', '')
        cfg = json.loads(Path(template['config']).read_text())
        name = f'tb21-v83-memory-mh-long80000-{task}-session-refill1-remote{host}-20261011'
        cfg['job_name'] = name
        cfg['datasets'][0]['task_names'] = [task]
        cfg['n_concurrent_trials'] = 1
        actor = cfg['agents'][0]
        actor['concurrency_group'] = name
        actor['kwargs']['api_base'] = f'http://109.22.128.{host}:18600/v1'
        assert actor['model_name'] == 'openai/Qwen/Qwen3.6-35B-A3B'
        assert actor['override_timeout_sec'] == 7200 and actor['kwargs']['llm_kwargs']['max_tokens'] == 80000
        assert actor['kwargs']['proposal_temperature'] == actor['kwargs']['incumbent_temperature'] == 1.
        cfg['environment']['kwargs']['manual_release'] = True
        JobConfig.model_validate(cfg)
        path = ROOT/'artifacts'/f'{name}.json'
        path.write_text(json.dumps(cfg, indent=2)+'\n')
        previous = dict(job=template['job'], config=template['config'], result=r)
        cells.append(dict(host=host, task=task, arm='tb32_infrastructure_refill', seed=template['seed'],
            agent_timeout_sec=7200., model_name=actor['model_name'], config=str(path),
            job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'),
            source_snapshot=tb['source_snapshot'], status='prepared', pid=None,
            benchmark='tb21_v83_long_reply_infrastructure', linked_manifest=str(TB),
            previous_infrastructure_attempts=[previous],
            infrastructure_refill_reason='Completed attempt lost its AgentBay session and produced no verifier reward; no actor budget change.'))
        linked.append(dict(benchmark='tb21_v83_long_reply_infrastructure', host=host,
            seed=template['seed'], tasks=[task], slots=1, config=str(path),
            job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'), pid=None,
            status='prepared', source_snapshot=tb['source_snapshot']))
        old_attempts.append(dict(task=task, result=r['result'], exception_type=e['exception_type'],
            failure_message_kind='session_deletion_failed' if 'session deletion failed' in e.get('exception_message','').lower() else 'invalid_session',
            previous_usage={key:r[key] for key in ['n_input_tokens', 'n_cache_tokens', 'n_output_tokens']}))
    m = json.loads(MANIFEST.read_text())
    if alive(m.get('scheduler_pid'), MARKER):
        os.kill(m['scheduler_pid'], signal.SIGTERM)
        while alive(m['scheduler_pid'],MARKER):time.sleep(.1)
    m = json.loads(MANIFEST.read_text())
    m['cells'] += cells
    if 'tb32_infrastructure_refill' not in m['arms']:
        m['arms'].append('tb32_infrastructure_refill')
    m.update(total_trials=len(m['cells']), linked_tb83_refills_added_at=datetime.now(timezone.utc).isoformat())
    save(m)
    tb['cells'] += linked
    tb.setdefault('additional_session_refill_queues', []).append(str(addition))
    TB.write_text(json.dumps(tb, indent=2)+'\n')
    out = dict(created_at=datetime.now(timezone.utc).isoformat(), cells=cells,
        old_attempts=old_attempts, new_trials=len(cells), source_snapshot=tb['source_snapshot'],
        active_original_workers_stopped=False, actor_method_changed=False,
        actor_timeout_sec=7200, primary_reply_cap=80000,
        environment_change='manual_release=True disables automatic VM release; explicit deletion at trial end remains.',
        cause_scope='VM session disappearance is observed; the exact provider cause is not established. '
                    'No claim that automatic expiry rather than another provider/session event caused it.',
        scheduling='Uses available slots in the existing eight-per-host research controller; linked back to TB32 progress. One refill per affected task.')
    addition.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(dict(queue=str(addition), added_tb_refills=len(cells), design_slots=m['total_trials'])))


if __name__ == '__main__':
    main()
