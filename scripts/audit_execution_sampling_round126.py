"""Read-only verification of the twelve finished online sampling trials."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')
ART = ROOT / 'artifacts'


def read(path):
    return json.loads(path.read_text())


def live(pid):
    p = Path(f'/proc/{pid}/stat')
    return p.exists() and p.read_text().rsplit(')', 1)[1].split()[0] != 'Z'


def main():
    manifest = read(ART / 'tb21_manifest_qwen35_execution_branch_round126_20261015.json')
    analysis = read(ART / 'tb21_analysis_qwen35_execution_branch_round126_20261015.json')
    queue = read(ART / 'tb21_queue_qwen35_execution_branch_round126_20261015.json')
    records = []
    for row in manifest['rows']:
        trial = next(t for t in analysis['trials'] if t['outcome'] == row['outcome'])
        directory = Path(row['outcome']).parent
        config = read(Path(row['configuration']))['agent']['kwargs']
        physical = [json.loads(l) for l in (directory / 'physical-rpc.jsonl').read_text().splitlines()]
        samples = {e['sample_id']: e for l in (directory / 'agent/cumulative_mcmc_events.jsonl').read_text().splitlines()
                   if (e := json.loads(l)).get('event') == 'sample'}
        native = {tuple(v[1] for v in r['usage']['output_token_logprobs']):
                  [v[0] for v in r['usage']['output_token_logprobs']]
                  for r in physical if 'output_token_logprobs' in r.get('usage', {})}
        likelihoods = all(tuple(s['completion_token_ids']) in native and
                          s['base_logprobs'] == native[tuple(s['completion_token_ids'])]
                          for s in samples.values())
        weights = True
        for event in trial['branch_events']:
            if event.get('particles') != 2:
                continue
            scores = event['scores']
            if row['arm'] == 'confidence_power':
                scores = [math.fsum(v for i in event[key] for v in samples[i]['base_logprobs'])
                          for key in ['primary_sample_ids', 'alternate_sample_ids']]
                weights &= scores == event['confidence_log_probabilities']
                beta = event['confidence_power_alpha'] - 1
            elif row['arm'] == 'execution_best2':
                selected = int(scores[1] > scores[0])
                weights &= event['selected'] == selected and event['probabilities'] == [1-selected, selected]
                continue
            else:
                beta = 4.
            w = [math.exp(beta * (s - max(scores))) for s in scores]
            weights &= all(math.isclose(p, v/sum(w), abs_tol=1e-12)
                           for p, v in zip(event['probabilities'], w))
        record = dict(task=row['task'], arm=row['arm'], native_likelihoods_match=likelihoods,
                      selection_weights_match=weights, samples=len(samples),
                      reply_caps_match=all(r.get('requested_output') == 80000 for r in physical),
                      model_config_match=config['api_base'] == 'http://127.0.0.1:18610/v1'
                          and config['llm_kwargs']['tokenizer_path'] == '/cpfs01/models/Qwen/Qwen3.5-35B-A3B'
                          and config['sampling_seed'] == 2026106101,
                      official_resources_cleanup_valid=all(trial[k] for k in
                          ['official_valid', 'resources', 'cleanup', 'billing_complete']))
        record['passed'] = all(v for k, v in record.items() if k not in ['task', 'arm', 'samples'])
        records.append(record)
    reservations = read(ART / 'shared_endpoint_actor_reservations_20261011.json')['reservations']
    workers_done = not live(queue['pid']) and not any(live(r['pid']) for r in queue['rows'])
    local_slots = [r for r in reservations if r['endpoint'] == '127.0.0.1:18610']
    result = dict(at=datetime.now(timezone.utc).isoformat(), trials=records,
                  all_workers_exited=workers_done, local_reservations=len(local_slots),
                  complete=len(records) == 12 and all(r['passed'] for r in records)
                      and workers_done and not local_slots,
                  scope='Recorded requests, native log probabilities, selection weights, original outcome checks and cleanup; no new model or verifier calls.')
    path = ART / 'execution_sampling_completion_round126_20261015.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
