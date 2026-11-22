"""Offline v28 pilot audit. Reads recorded trials; never calls a model or grader."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from audit_tb21_v27_search import commands, elapsed


ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2')


def audit_trial(path):
    data = json.loads(path.read_text())
    agent = data.get('agent_result') or {}
    meta = (agent.get('metadata') or {}).get('cumulative_mcmc_power') or {}
    events = [json.loads(line) for line in
              (path.parent / 'agent/cumulative_mcmc_events.jsonl').read_text().splitlines()
              if line.strip()]
    samples = {e['sample_id']: e for e in events if e['event'] == 'sample'}
    proposals = [e for e in events if e['event'] == 'proposal']
    archived = [e for e in events if e['event'] == 'completed_candidate_saved']
    reviews = [e for e in events if e['event'] == 'candidate_review']
    counts = Counter()
    distances = []
    failed_distances = []
    for proposal in proposals:
        cut = proposal['cut_point']
        current = proposal['current_sample_ids'][cut:]
        proposed = proposal['proposed_sample_ids'][cut:]
        distances.append(len(current))
        counts['valid_proposals'] += 1
        counts['accepted'] += bool(proposal['accepted'])
        counts['last_two_turn_cut'] += len(current) <= 2
        counts['cut_distance_over_eight'] += len(current) > 8
        counts['no_command_suffix'] += not any(commands(samples[i]) for i in proposed)
        counts['same_suffix_commands'] += (
            tuple(commands(samples[i]) for i in current)
            == tuple(commands(samples[i]) for i in proposed))
        counts['terminal_to_terminal'] += bool(current and proposed
            and samples[current[-1]].get('terminal') and samples[proposed[-1]].get('terminal'))
        counts['repetition_nonzero'] += proposal.get('repetition_log_adjustment', 0) != 0
    for event in events:
        kind = event['event']
        if kind in ('proposal_failed', 'mcmc_deferred'):
            counts[kind] += 1
            counts[kind + ':' + event.get('reason', 'unknown')] += 1
        if kind == 'proposal_failed':
            failed_distances.append(len(event['current_sample_ids'])-event['cut_point'])
        if kind == 'candidate_ranking':
            counts['ranking_checks'] += 1
            counts['ranking_inconsistent'] += event['confirmation'].get('consistent') is not True
        if kind == 'stage_selected':
            counts['replayed_commands'] += event.get('prefix_commands_reexecuted', 0)
        if kind in ('generation_incomplete', 'generation_invalid_action',
                    'candidate_review_failed', 'candidate_ranking_failed',
                    'completion_repair_interrupted', 'state_probe_failed',
                    'execution_interrupted_kept_live'):
            counts[kind] += 1
    signatures = {tuple(command for i in e['selected_sample_ids']
                        for command in commands(samples[i])) for e in archived}
    review_lines = []
    for line, event in enumerate(events, 1):
        if event['event'] == 'candidate_review':
            checks = event['numeric_checks']
            review_lines.append(dict(line=line, candidate=event['candidate_id'],
                status=event['status'], findings=len(event['findings']),
                numeric_checks=len(checks), numeric_grounded=sum(c.get('grounded') is True for c in checks),
                numeric_failed=sum(c.get('passes') is False for c in checks)))
    first_review = next(e['timestamp'] for e in events if e['event'] == 'candidate_review_input')
    first_review_at = datetime.fromisoformat(first_review)
    start_at = datetime.fromisoformat(data['agent_execution']['started_at'])
    task = path.parent.name.split('__')[0]
    baseline_path = next(BASE.glob(task + '__*/result.json'), None)
    baseline = json.loads(baseline_path.read_text()) if baseline_path else {}
    grader = json.loads((path.parent / 'verifier/ctrf.json').read_text())
    final = next(e for e in events if e['event']=='final_candidate_selected')
    selected_archive = next((e for e in archived if e['candidate_id']==final['selected_candidate']), None)
    return dict(task=task, result_path=str(path),
        reward=((data.get('verifier_result') or {}).get('rewards') or {}).get('reward'),
        error=(data.get('exception_info') or {}).get('exception_type'),
        full2_reward=((baseline.get('verifier_result') or {}).get('rewards') or {}).get('reward'),
        full2_agent_seconds=elapsed(baseline),
        full2_output_tokens=(baseline.get('agent_result') or {}).get('n_output_tokens', 0),
        agent_seconds=elapsed(data), output_tokens=agent.get('n_output_tokens', 0),
        input_tokens=agent.get('n_input_tokens', 0),
        sampled_turns=len(samples), retained_turns=meta.get('turns'),
        retained_state_published=meta.get('retained_state_published'),
        accepted_state_turns=len(json.loads((path.parent/'agent/accepted_state.json').read_text())['turns']),
        archives=len(archived), archive_unique_command_sequences=len(signatures),
        initial_reviewed_candidates=sum(not e['candidate_id'].startswith('repaired-') for e in reviews),
        review_start_minutes=(first_review_at-start_at).total_seconds()/60,
        review_seconds=meta.get('review_wall_seconds', 0), review_calls=meta.get('review_calls', 0),
        repair_rounds=meta.get('repair_rounds', 0), review_log=review_lines,
        selected=(meta.get('final_candidate_selection') or {}).get('selected_candidate'),
        selected_matches_saved_archive=(final['selected_sample_ids']==selected_archive['selected_sample_ids']
                                        if selected_archive else None),
        proposal_seconds=meta.get('proposal_wall_seconds', 0),
        valid_proposal_seconds=sum(p.get('proposal_wall_seconds', 0) for p in proposals),
        failed_proposal_seconds=sum(e.get('proposal_wall_seconds', 0) for e in events
                                    if e['event'] == 'proposal_failed'),
        generation_seconds=sum(e.get('wall_seconds', 0) for e in events if e['event']=='model_generation'),
        restore_seconds=sum(e.get('wall_seconds', 0) for e in events if e['event']=='checkpoint_loaded'),
        median_cut_distance=median(distances) if distances else None,
        failed_cut_distances=failed_distances,
        median_failed_cut_distance=median(failed_distances) if failed_distances else None,
        counts=dict(counts),
        failed_tests=[t['name'] for t in grader.get('results', {}).get('tests', []) if t['status']!='passed'])


def main():
    manifest = json.loads((ROOT/'configs/artifact_mcmc_v28_pilot_manifest_r2.json').read_text())
    output = dict(checked_at=datetime.now(timezone.utc).isoformat(),
                  scope='12 recorded v28-r2 trials; archived candidates were not separately graded', arms={})
    for arm, spec in manifest['jobs'].items():
        rows = [audit_trial(p) for p in sorted((ROOT/'jobs'/spec['name']).glob('*/result.json'))]
        counts = Counter()
        for row in rows:
            counts.update(row['counts'])
        aggregate = dict(tasks=len(rows), passed=sum(r['reward']==1 for r in rows), counts=dict(counts))
        for key in ('agent_seconds', 'output_tokens', 'input_tokens', 'proposal_seconds',
                    'valid_proposal_seconds', 'failed_proposal_seconds', 'generation_seconds',
                    'restore_seconds', 'review_seconds', 'review_calls', 'repair_rounds',
                    'full2_agent_seconds', 'full2_output_tokens'):
            aggregate[key] = sum(r[key] or 0 for r in rows)
        output['arms'][arm] = dict(job=spec['name'], aggregate=aggregate, rows=rows)
        print(arm, json.dumps(aggregate))
        for r in rows:
            print(json.dumps({k:r[k] for k in ('task','reward','archives',
                'archive_unique_command_sequences','median_cut_distance','selected',
                'review_start_minutes','repair_rounds')}, ensure_ascii=False))
    path = ROOT/'artifacts/tb21_v28_20260914/search_audit_20260915.json'
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n')
    print('Audit artifact:', path)


if __name__ == '__main__':
    main()
