"""Read-only live and paired outcome/cost summary for the development pilot."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts.run_research_value_mh import MANIFEST, collect
from scripts.run_tb21_v79_sampling import ROOT, alive


def event_metrics(job):
    counts = Counter(); totals = Counter(); final = {}
    paths = sorted(Path(job).glob('*/agent/cumulative_mcmc_events.jsonl'))
    if not paths:
        return dict(events={}, totals={}, final={})
    for line in paths[-1].open():
        # Sample payloads may contain whole reasoning and terminal transcripts.
        kind = line.split('"', 4)[3]
        counts[kind] += 1
        if kind == 'exact_token_proposal':
            row = json.loads(line)
            totals['scored_proposals'] += 1
            totals['accepted_proposals'] += row['accepted']
            totals['proposal_wall_sec'] += row['proposal_wall_seconds']
        elif kind == 'public_value_scored':
            row = json.loads(line)
            totals['critic_prefixes'] += 1
            totals['critic_prompt_tokens'] += row['prompt_tokens']
            totals['critic_output_tokens'] += row['completion_tokens']
        elif kind in ('practical_experience_mh_summary', 'environment_promoted',
                      'sampling_interrupted'):
            final[kind] = json.loads(line)
    return dict(events=dict(counts), totals=dict(totals), final=final)


def main():
    manifest = collect(json.loads(MANIFEST.read_text()))
    rows = []
    for cell in manifest['cells']:
        row = dict(task=cell['task'], arm=cell['arm'], host=cell['host'],
                   status=cell['status'], seed=cell['seed'],
                   official_agent_timeout_sec=cell['agent_timeout_sec'],
                   process_alive=alive(cell.get('pid')), job=cell['job'])
        row.update(event_metrics(cell['job']))
        row['phase'] = ('completed' if cell.get('result') else
            'verifier_or_artifact_collection' if 'practical_experience_mh_summary' in row['final'] else
            'agent_execution' if row['events'].get('root_snapshot') else
            'environment_preparation' if row['process_alive'] else cell['status'])
        if cell.get('result'):
            row['result'] = cell['result']
        rows.append(row)
    summary = {}
    for arm in manifest['arms']:
        arm_rows = [r for r in rows if r['arm'] == arm]
        done = [r for r in arm_rows if 'result' in r]
        scored = [r for r in done if r['result']['exception'] is None
                  and r['result']['reward'] is not None]
        summary[arm] = dict(total=len(arm_rows), completed=len(done),
            scored=len(scored), passed=sum(r['result']['reward'] == 1 for r in scored),
            errors=sum(r['result']['exception'] is not None for r in done),
            running=sum(r['process_alive'] for r in arm_rows),
            tokens_completed_only=dict(input=sum(r['result']['n_input_tokens'] for r in done),
                output=sum(r['result']['n_output_tokens'] for r in done),
                cache=sum(r['result']['n_cache_tokens'] for r in done)))
    guide = {r['task']:r for r in rows if r['arm']=='guide' and 'result' in r
             and r['result']['exception'] is None and r['result']['reward'] is not None}
    pairs = {}
    for arm in manifest['arms']:
        if arm == 'guide': continue
        common = [r for r in rows if r['arm'] == arm and r['task'] in guide
                  and 'result' in r and r['result']['exception'] is None
                  and r['result']['reward'] is not None]
        arm_output = sum(r['result']['n_output_tokens'] for r in common)
        guide_output = sum(guide[r['task']]['result']['n_output_tokens'] for r in common)
        pairs[arm] = dict(common_scored_tasks=len(common),
            method_passed=sum(r['result']['reward']==1 for r in common),
            guide_passed=sum(guide[r['task']]['result']['reward']==1 for r in common),
            output_token_ratio=arm_output/guide_output if guide_output else None,
            gains=[r['task'] for r in common if r['result']['reward']==1
                   and guide[r['task']]['result']['reward']==0],
            losses=[r['task'] for r in common if r['result']['reward']==0
                    and guide[r['task']]['result']['reward']==1])
    report = dict(at=datetime.now(timezone.utc).isoformat(),
        scheduler_alive=alive(manifest.get('scheduler_pid'),b'scripts.run_research_value_mh'),
        summary=summary, paired_against_guide=pairs, cells=rows,
        evaluation_scope='Four development tasks; partial results and task selection '
                         'cannot establish held-out improvement. Common upper limits '
                         'do not imply equal realized token or environment cost.')
    path = ROOT/'artifacts/research_value_mh_v1_progress_20261011.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('at','scheduler_alive','summary','paired_against_guide')}))


if __name__ == '__main__':
    main()
