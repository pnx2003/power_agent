"""Offline reconstruction of portfolio MH proposals and cut roles."""

from collections import Counter
import datetime
import json
import math
from pathlib import Path
import re

from power_agent.decision_cut_kernel import decision_cut_probabilities


ROOT = Path(__file__).resolve().parents[1]


def commands(sample):
    try:
        reply = json.loads(sample['response'])
    except json.JSONDecodeError:
        return [], 'invalid_serialized_response'
    result = [c['keystrokes'] for c in reply.get('commands', [])]
    if not result:
        return result, 'empty_command_completion_or_noop'
    if any('cat >' in c and 'portfolio_optimized.' in c for c in result):
        return result, 'implementation_write'
    if any('benchmark.py' in c and 'cat ' not in c for c in result):
        return result, 'benchmark_execution'
    return result, 'inspection_build_or_check'


def analyze(host, tag):
    job = ROOT / f'jobs/tb21-v73-decision-token-{tag}-pilot16-remote{host}-c8-20261004'
    trial = next(job.glob('portfolio-optimization__*'))
    path = trial / 'agent/cumulative_mcmc_events.jsonl'
    samples = {}
    current = []
    proposal_samples = None
    rows = []
    cache_hits = []
    stages = []
    counters = Counter()
    terminal_incumbent = None
    for line in path.open():
        event = json.loads(line)
        kind = event['event']
        if kind == 'sample':
            samples[event['sample_id']] = event
            (proposal_samples if proposal_samples is not None else current).append(event['sample_id'])
        elif kind == 'decision_token_cut_draw':
            proposal_samples = []
        elif kind == 'tool_transition_cache_hit':
            cache_hits.append(dict(sample=event['sample_id'], source=event['source_sample_id']))
        elif kind == 'exact_token_proposal':
            if event['stage'] == 2 and terminal_incumbent is None:
                terminal_incumbent = list(current)
            index = event['cut_turn_index']
            cut_role = commands(samples[current[index]])[1] if index < len(current) else 'partial_unexecuted_response'
            generated_roles = [commands(samples[sid])[1] for sid in proposal_samples]
            code_rewrite = 'implementation_write' in generated_roles
            counters['proposals'] += 1
            counters['accepted'] += event['accepted']
            if event['stage'] == 2:
                counters['terminal_stage_proposals'] += 1
                counters['terminal_stage_implementation_rewrites'] += code_rewrite
                counters['terminal_stage_implementation_rewrite_accepts'] += code_rewrite and event['accepted']
                counters['terminal_stage_without_implementation_rewrite'] += not code_rewrite
                counters['terminal_stage_shortened'] += event['proposed_tokens'] < event['current_tokens']
                counters['terminal_stage_shortened_accepted'] += (event['accepted']
                    and event['proposed_tokens'] < event['current_tokens'])
            public_benchmarks = []
            for sid in proposal_samples:
                output = samples[sid]['terminal_output']
                lines = [line for line in output.splitlines() if re.search(
                    r'Speedup:|Python baseline time:|C optimized time:|ALL TESTS PASSED|error:|Traceback|Error:', line)]
                if lines:
                    public_benchmarks.append(dict(sample=sid, excerpts=lines))
            base_term = 2 * (event['proposed_base'] - event['current_base'])
            q_term = event['current_proposal'] - event['proposed_proposal']
            cut_term = math.log(event['reverse_cut_probability'] / event['forward_cut_probability'])
            rows.append(dict(stage=event['stage'], iteration=event['iteration'],
                             cut=event['token_cut'], cut_role=cut_role,
                             boundary=event['cut_turn_offset'] == 0,
                             accepted=event['accepted'], generated_sample_ids=proposal_samples,
                             generated_roles=generated_roles,
                             implementation_rewritten=code_rewrite,
                             token_delta=event['proposed_tokens'] - event['current_tokens'],
                             generated_suffix_tokens=event['proposed_tokens'] - event['token_cut'],
                             base_term=base_term, proposal_term=q_term, cut_term=cut_term,
                             log_acceptance=event['log_acceptance_ratio'],
                             public_outputs=public_benchmarks))
            if event['accepted']:
                current = current[:index] + proposal_samples
            proposal_samples = None
        elif kind == 'exact_token_stage_selected':
            stages.append(dict(stage=event['stage'], reconstruction_matches=current == event['selected_sample_ids'],
                               selected_sample_ids=list(event['selected_sample_ids'])))
            current = list(event['selected_sample_ids'])
    for hit in cache_hits:
        hit['role'] = commands(samples[hit['sample']])[1]
    # Examine the incumbent just before terminal-stage MH, rather than only
    # its final shortened state. These IDs follow actual pre-proposal samples.
    boundaries, scores, cursor = [], [], 0
    for sid in terminal_incumbent:
        boundaries.append(dict(cut=cursor, sample=sid, role=commands(samples[sid])[1]))
        scores.extend(samples[sid]['base_logprobs'])
        cursor += len(samples[sid]['completion_token_ids'])
    law = decision_cut_probabilities(list(range(cursor)), cursor, scores,
                                     [b['cut'] for b in boundaries])
    for boundary in boundaries:
        boundary['cut_probability'] = law[boundary['cut']]
        boundary['in_last_four_boundary_component'] = boundary in boundaries[-4:]
    return dict(host=host, temperature=.5 if host == 145 else .8,
                trial=str(trial), counts=dict(counters), cache_hits=cache_hits,
                stages=stages, terminal_incumbent_boundaries=boundaries, proposals=rows,
                limitation='Public tests only for proposals; no hidden grading of rejected candidates. This audit focuses on stage 2 of these two completed records.')


if __name__ == '__main__':
    result = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  arms=[analyze(145, 'T05'), analyze(152, 'T08')])
    path = ROOT / 'artifacts/v73_portfolio_proposal_diagnosis_20261004.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    for arm in result['arms']:
        print(json.dumps({k: v for k, v in arm.items() if k != 'proposals'}, indent=2))
