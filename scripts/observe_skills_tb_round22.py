"""Read actual original runner phases and preserve terminal attempt accounting."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

from scripts.analyze_v68_results import result_metadata
from scripts.run_tb21_v79_sampling import alive
from scripts.shared_endpoint_actor_reservations import snapshot

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT/'artifacts/skills_tb_round22_live_and_cost_maintenance_20261012.json'
COST_OBSERVATION = ROOT/'artifacts/skills_round22_official_cost_observation_20261012.json'
TEMPLATE = OUT


def tail(path, count=65536):
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size-count))
        return stream.read().decode(errors='replace')


def live_rows(cells, benchmark):
    rows = []
    for c in cells:
        if not alive(c.get('pid')):
            continue
        cfg = json.loads(Path(c['config']).read_text())
        for trial in Path(c['job']).glob('*'):
            if not trial.is_dir() or (trial/'result.json').exists():
                continue
            log = trial/'trial.log'
            text = tail(log) if log.exists() else ''
            events = []
            event_path = trial/'agent/cumulative_mcmc_events.jsonl'
            if event_path.exists():
                for line in tail(event_path).splitlines()[-20:]:
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    events.append({k: e[k] for k in ('event', 'stage', 'timestamp') if k in e})
            names = [e.get('event') for e in events]
            stage = 'environment_preparation'
            if event_path.exists():
                stage = 'actor_loop'
            if 'publication_started' in names:
                stage = 'publication'
            if 'publication_completed' in names or 'practical_experience_mh_summary' in names:
                stage = 'verification_or_finalization'
            kwargs = cfg['agents'][0]['kwargs']
            rows.append(dict(benchmark=benchmark, task=trial.name, host=c['host'],
                pid=c['pid'], endpoint=kwargs['api_base'], stage=stage,
                log=str(log), log_age_seconds=round(time.time()-log.stat().st_mtime, 2) if log.exists() else None,
                latest_events=events,
                observed_transport_errors=[x for x in ('NoValidSession', 'AgentBayDeletionError', 'keepalive failed') if x in text],
                official_actor_timeout=c.get('agent_timeout_sec', cfg['agents'][0].get('override_timeout_sec')),
                per_response_tokens=kwargs['llm_kwargs']['max_tokens']))
    return rows


def attempt_costs(manifest):
    rows = []
    seen = set()
    def collect(obj, task):
        if isinstance(obj, dict):
            candidates = []
            if obj.get('job'):
                candidates += list(Path(obj['job']).glob('*/result.json'))
            for key in ('result_path', 'result'):
                if isinstance(obj.get(key), str):
                    candidates.append(Path(obj[key]))
            for path in candidates:
                if path in seen or not path.is_file():
                    continue
                seen.add(path)
                r = result_metadata(path)
                rows.append(dict(task=task, result=str(path), raw_reward=r['reward'],
                    exception_type=(r.get('exception') or {}).get('exception_type'),
                    actor_executed=r.get('agent_execution') is not None,
                    usage={k: r.get(k) or 0 for k in ('n_input_tokens', 'n_output_tokens', 'n_cache_tokens')}))
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    collect(v, task)
        elif isinstance(obj, list):
            for v in obj:
                collect(v, task)
    for c in manifest['cells']:
        collect(c, c['task'])
    return dict(attempts=len(rows), tokens={k: sum(r['usage'][k] for r in rows)
        for k in ('n_input_tokens', 'n_output_tokens', 'n_cache_tokens')}, rows=rows,
        scope='All retained current and archived original Skills terminal results, deduplicated; includes integration/infra costs; excludes unfinalized live usage; not final all-in bill.', USD_available=False)


def main():
    m = json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    costs = json.loads(COST_OBSERVATION.read_text())
    tb = json.loads((ROOT/'artifacts/v83_long_reply_launch_20261011.json').read_text())
    out = json.loads((OUT if OUT.exists() else TEMPLATE).read_text())
    valid = [r for r in costs['rows'] if r['grade_classification']=='official_tests_completed']
    stages = live_rows(m['cells'], 'Skills') + live_rows(tb['cells'], 'TB')
    registry = snapshot()
    out.update(at=datetime.now(timezone.utc).isoformat(), original_scheduler=dict(pid=m['scheduler_pid'], alive=alive(m['scheduler_pid'], b'scripts.run_v83_skillsbench')),
        queue_status=dict(Counter(c['status'] for c in m['cells'])),
        official_effective_scores=dict(tasks=len(valid), fullpass=sum(r['reward']['reward']==1 for r in valid), reward_sum=sum(r['reward']['reward'] for r in valid), mean=sum(r['reward']['reward'] for r in valid)/len(valid), native_saved_PPT_original_actor_pass_separate=True),
        official_effective_costs=costs['error_free_official_execution'], historical_descriptive_base=costs['historical_descriptive_pairs'],
        all_original_terminal_attempt_costs=attempt_costs(m), current_live_actual_stages=stages,
        actual_stage_counts=dict(Counter(r['benchmark']+':'+r['stage'] for r in stages)),
        combined_shared_reservations=dict(Counter({e: sum(r['slots'] for r in registry['reservations'] if r['endpoint']==e) for e in set(r['endpoint'] for r in registry['reservations'])})))
    promotion = json.loads((ROOT/'artifacts/skills_metadata_retry_promotion_20261012.json').read_text())
    out['lab_metadata_transport_recovery'].update(proof_passed=True, current_proof_phase='completed', promotion=str(ROOT/'artifacts/skills_metadata_retry_promotion_20261012.json'), new_scheduler=promotion['new_parent_scheduler'], policy_files_byte_equal=promotion['policy_files_byte_equal'], promoted_prepared_unstarted_tasks=len(promotion['promoted_prepared_unstarted_tasks']), once_refill_status=next(c['status'] for c in m['cells'] if c['task']=='lab-unit-harmonization'))
    drone = next(c for c in m['cells'] if c['task']=='drone-planning-control')
    out['drone_dependency_recovery'].update(status=drone['status'], pid=drone.get('pid'), runner_live=alive(drone.get('pid')), blocked_only_by_host4TBreservations=False)
    publication = []
    for c in tb['cells']:
        if 'publication-refill1' not in c['job']:
            continue
        paths = list(Path(c['job']).glob('*/result.json'))
        rows = [result_metadata(p) for p in paths]
        publication.append(dict(task=c['tasks'][0], pid=c.get('pid'), live=alive(c.get('pid')), result=rows))
    out['publication_refill_readback']=publication
    if (ROOT/'artifacts/skills_independent_pair_owner_handoff_readback_20261012.json').exists():
        out['independent_pair_owner_handoff']=json.loads((ROOT/'artifacts/skills_independent_pair_owner_handoff_readback_20261012.json').read_text())
    if (ROOT/'artifacts/skills_lean_fixed_toolchain_native_proof_20261012.json').exists():
        out['lean_original_public_dependency_native_proof']=json.loads((ROOT/'artifacts/skills_lean_fixed_toolchain_native_proof_20261012.json').read_text())
    OUT.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps({k: out[k] for k in ('at', 'original_scheduler', 'official_effective_scores', 'actual_stage_counts', 'combined_shared_reservations')}))


if __name__=='__main__':
    main()
