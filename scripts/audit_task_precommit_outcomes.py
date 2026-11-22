"""Audit completed literal-memo trials and returned costs against frozen guide."""
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'artifacts/research_expanded_boundary_launch_20261011.json'
OUTPUT = ROOT / 'artifacts/task_precommit_outcome_audit_20261011.json'


def main():
    manifest = json.loads(MANIFEST.read_text())
    rows = []
    for cell in manifest['cells']:
        if cell['arm'] != 'task_precommit':
            continue
        result = cell['result']
        control = next(c for c in manifest['cells']
                       if c['job'] == cell['matched_guide_job'])['result']
        path = next(Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
        events = [json.loads(line) for line in path.read_text().splitlines()]
        compilers = [e for e in events if e['event'] == 'task_precommit_returned']
        compiler_budget = next(e for e in events if e['event'] == 'task_precommit_budget')
        summary = next(e for e in events if e['event'] == 'v78_run_summary')
        sample_tokens = sum(len(e['completion_token_ids']) for e in events if e['event'] == 'sample')
        compile_tokens = sum(e['usage']['completion_tokens'] for e in compilers)
        extra = summary['returned_decode_tokens'] - sample_tokens - compile_tokens
        interrupted = [e for e in events if e['event'] == 'sampling_interrupted']
        cuts = [e for e in events if e['event'] == 'exact_token_stage_selected']
        interrupted_poll = any(e['event'] == 'interrupted_poll_kept_live' for e in events)
        remaining_partial = cuts[-1]['partial_turn_tokens'] if cuts else 0
        explanation = 'Every returned actor token also appears in an executed sample event.'
        if extra and interrupted_poll:
            explanation = ('Returned generation was charged before a poll whose execution was interrupted. '
                           'An interrupted empty poll is not appended as a completed sample. '
                           'The unlogged response token ids cannot be independently reconstructed from sample events.')
        elif extra and extra == remaining_partial and interrupted:
            explanation = ('The last exact-token stage retained a partial generated response of this length. '
                           'It was charged on return but had no completed action/sample event.')
        elif extra:
            explanation = 'Returned-versus-sample difference requires additional diagnosis.'
        rows.append(dict(task=cell['task'], model=cell['model_name'], host=cell['host'], seed=cell['seed'],
            method_reward=result['reward'], guide_reward=control['reward'],
            compiler_valid=[e['valid'] for e in compilers],
            requirements=[e['retained_requirements'] for e in compilers],
            compiler_output_tokens=compile_tokens,
            compiler_input_tokens=sum(e['usage']['prompt_tokens'] for e in compilers),
            compiler_elapsed=compiler_budget['compiler_elapsed_seconds'],
            actor_remaining_sampling_seconds=compiler_budget['actor_remaining_sampling_seconds'],
            original_sampling_seconds=compiler_budget['total_sampling_budget_seconds'],
            memo_attached=compiler_budget['memo_attached'], recorded_sample_token_ids=sample_tokens,
            result_output_tokens=result['n_output_tokens'], budget_reported_tokens=summary['returned_decode_tokens'],
            result_matches_budget=result['n_output_tokens'] == summary['returned_decode_tokens'],
            returned_tokens_outside_completed_sample_events=extra,
            last_retained_partial_tokens=remaining_partial, interrupted_poll=interrupted_poll,
            sampling_interrupted=interrupted, returned_cost_explanation=explanation,
            unreturned_usage_unknown=sum(e['event'] == 'task_precommit_failed' and e.get('unreturned_usage_unknown', False)
                                         for e in events),
            scope='Offline outcomes and costs; no online hidden reward or actual same-prefix coupling.'))
    report = dict(at=datetime.now(timezone.utc).isoformat(), rows=rows, total=len(rows),
        valid_memos=sum(all(r['compiler_valid']) and r['memo_attached'] for r in rows),
        compiler_output_tokens=sum(r['compiler_output_tokens'] for r in rows),
        compiler_input_tokens=sum(r['compiler_input_tokens'] for r in rows),
        budget_result_checks=sum(r['result_matches_budget'] for r in rows),
        completed_sample_events_cover_all_returned_tokens=sum(r['returned_tokens_outside_completed_sample_events'] == 0 for r in rows),
        gains=sum(r['method_reward'] == 1 and r['guide_reward'] == 0 for r in rows),
        losses=sum(r['method_reward'] == 0 and r['guide_reward'] == 1 for r in rows),
        method_passes=sum(r['method_reward'] == 1 for r in rows),
        guide_passes=sum(r['guide_reward'] == 1 for r in rows), actual_common_prefix_verified=False,
        cost_evidence=['DiagnosticExperienceLLM charges returned new token ids before action execution.',
                       'Exact-token responses are appended to billed responses before sample completion.',
                       'An interrupted empty poll preserves live state without inventing a completed sample.'],
        compiler_cache_accounting='Missing compiler cache counts use zero placeholders; compiler uncached input is an upper bound.',
        interpretation='All returned costs use final result/returned-budget agreement, not completed sample events alone. Tokens are not dollars.')
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'rows'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
