"""Read original events for tasks with observed official verifier execution."""
from datetime import datetime, timezone
import json
from pathlib import Path
from scripts.watch_skills_mapped_official_scores import observe


def main():
    observation = observe()
    observation_path = Path('artifacts/skills_valid_official_score_observation_20261011.json')
    observation_path.write_text(json.dumps(observation,indent=2)+'\n')
    rows = []
    for scored in observation['completed_mapped_scores']:
        if not scored.get('official_tests_executed'):
            continue
        directory = Path(scored['result']).parent
        result = json.loads(Path(scored['result']).read_text())
        event_path = directory/'agent/cumulative_mcmc_events.jsonl'
        events = [json.loads(line) for line in event_path.read_text().splitlines()]
        summaries = [e for e in events if e['event']=='practical_experience_mh_summary']
        summary = summaries[-1] if summaries else {}
        stages = [e for e in events if e['event']=='exact_token_stage_selected']
        proposals = [e for e in events if e['event'] in ('exact_token_proposal','exact_token_proposal_failed')]
        samples = [e for e in events if e['event']=='sample']
        usage = result.get('agent_result') or {}
        rows.append(dict(task=scored['task'], result_path=scored['result'],
            original_events_path=str(event_path), reward=scored['reward'],
            actor_usage={k:usage.get(k) for k in ('n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd')},
            sampling_target=summary.get('target'),
            scored_proposals=summary.get('scored_proposals'),
            accepted_proposals=summary.get('accepted_proposals'),
            proposal_timeouts=summary.get('proposal_timeouts'),
            all_returned_tokens=summary.get('returned_tokens'),
            completed_sample_event_tokens=sum(len(e.get('completion_token_ids') or []) for e in samples),
            reported_proposal_wall_seconds=sum(e.get('proposal_wall_seconds',0) for e in proposals),
            model_sampling_compute=summary.get('sampling_compute'),
            stages=[dict(stage=e['stage'], full_stage_wall_seconds=e.get('stage_wall_seconds'),
                scored_proposals=e.get('scored_proposals'), accepts=e.get('accepts'),
                proposal_failures=e.get('proposal_failures'),
                reported_proposal_wall_seconds=sum(p.get('proposal_wall_seconds',0) for p in proposals if p.get('stage')==e['stage'])) for e in stages],
            sampling_interruption_reasons=[dict(stage=e.get('stage'),reason=e.get('reason'),
                phase=e.get('incumbent_phase')) for e in events if e['event']=='sampling_interrupted']))
    output = dict(at=datetime.now(timezone.utc).isoformat(),
        official_score_observation_at=observation['at'], tasks=len(rows), rows=rows,
        scope='Observed official scores only. Reported proposal event durations are not the full MH overhead: snapshots/restore/model/tool intervals may overlap. Full-stage wall time includes incumbent continuation and execution; it cannot be attributed entirely to MH. Returned tokens are actual paid generation, not dollars. No base or causal benefit comparison is available for these tasks; zero accepted proposals on a passing task does not establish a method ablation result.')
    Path('artifacts/skills_valid_search_cost_audit_20261011.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(tasks=len(rows), rows=[{k:r[k] for k in ('task','reward','scored_proposals','accepted_proposals','proposal_timeouts','reported_proposal_wall_seconds')} for r in rows])))


if __name__ == '__main__':
    main()
