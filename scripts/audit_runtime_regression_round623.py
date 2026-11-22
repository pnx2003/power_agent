"""Compare historical and recent runs using their saved outcomes and requests."""
import collections
import json
from pathlib import Path
import statistics
import time

from scripts.audit_seed_triplets_round621 import inventory, D
from scripts.queue_evidence_round593 import read, write
from scripts.analyze_evidence_round593 import score_rows


def quantiles(values):
    if not values:
        return None
    values = sorted(values)
    return dict(mean=statistics.mean(values), median=statistics.median(values),
                p90=values[int((len(values)-1)*.9)])


def audit(domain, seed, arm, folder):
    job = read(folder/'job.json')
    scores = score_rows(job)
    result = dict(domain=domain, seed=seed, arm=arm, folder=str(folder), completed=len(scores),
                  score=100*sum(x[0] for x in scores.values())/sum(x[1] for x in scores.values()) if scores else None)
    errors = collections.Counter()
    stops = collections.Counter()
    executions, outputs, turns, active, phases = [], [], [], [], collections.Counter()
    task_rows = []
    if domain == 'tb':
        selected = read(folder/'terminal_scores.json').get('selected_outcomes', {})
        for task, path in selected.items():
            # Token-by-token rollout arrays are large and irrelevant to this audit.
            text = Path(path).read_text()
            start, end = text.find('"rollout_details":'), text.rfind('"metadata":')
            if 0 <= start < end:
                text = text[:start] + '"rollout_details": [],\n    ' + text[end:]
            outcome = json.loads(text)
            meta = (outcome.get('actor_metadata') or {}).get('metadata', {})
            sampler = meta.get('cumulative_mcmc_power', {})
            stop = sampler.get('sampler_stop_reason')
            stops[str(stop)] += 1
            exc = outcome.get('original_exception') or {}
            if exc: errors[exc.get('exception_type', 'unknown')] += 1
            outputs.append((outcome.get('physical_RPC') or {}).get('known_output_tokens', 0))
            turns.append(meta.get('n_episodes', 0))
            observations = meta.get('progress_sampling_round355', {}).get('observations', [])
            active.extend(bool(x.get('active')) for x in observations)
            for phase in meta.get('registered_sampling_round335', {}).get('phases', []):
                phases[str((phase.get('parameters') or {}))] += 1
            task_rows.append(dict(task=task, reward=outcome.get('raw_reward'), stop=stop,
                                  turns=meta.get('n_episodes'), output_tokens=outputs[-1],
                                  seconds=outcome.get('seconds')))
    else:
        for row in read(folder/'manifest.json').get('rows', []):
            if not row.get('valid') or not row.get('attempt_directory'): continue
            paths=list((Path(row['attempt_directory'])/'artifacts').glob('*/*/result.json'))
            if not paths: continue
            outcome=read(paths[0])
            errors[str(outcome.get('error_category'))] += 1
            duration=outcome.get('timing', {}).get('agent_execution')
            if duration is not None: executions.append(duration)
            usage=outcome.get('final_metrics') or {}
            outputs.append(usage.get('total_completion_tokens', 0) or 0)
            turns.append(outcome.get('n_tool_calls', 0) or 0)
            task_rows.append(dict(task=row['task'], reward=row.get('reward'),
                                  error=outcome.get('error'), category=outcome.get('error_category'),
                                  execution_seconds=duration, tool_calls=turns[-1], output_tokens=outputs[-1],
                                  skill_mode=outcome.get('skill_mode'), skill_source=outcome.get('skill_source')))
    durations, token_rates = [], []
    calls, statuses, parameter_counts = 0, collections.Counter(), collections.Counter()
    callfile=folder/'physical_calls.jsonl'
    if callfile.exists():
        for line in callfile.open():
            if not line.endswith('\n'):continue
            row=json.loads(line)
            calls+=1; statuses[str(row.get('status'))]+=1
            if row.get('status')!=200:continue
            seconds=row.get('seconds', 0) or 0
            durations.append(seconds)
            tokens=(row.get('usage') or {}).get('completion_tokens', 0) or 0
            if seconds>0:token_rates.append(tokens/seconds)
            parameter_counts[str(row.get('parameters'))]+=1
            plan=row.get('progress_plan') or {}
            if plan.get('observed_new_public_cycle'):active.append(bool(plan.get('state', {}).get('active')))
    result.update(error_categories=dict(errors), sampler_stops=dict(stops),
                  execution_seconds=quantiles(executions), output_tokens_per_task=quantiles(outputs),
                  turns_or_tools=quantiles(turns), active_fraction=statistics.mean(active) if active else None,
                  requests=calls, statuses=dict(statuses), request_seconds=quantiles(durations),
                  request_output_tokens_per_second=quantiles(token_rates), parameters=dict(parameter_counts),
                  terminal_phase_parameters=dict(phases), tasks=task_rows)
    return result


def main():
    inv=inventory(); results=[]
    for domain,seeds in [('tb',[0,2027,2029,2030,2031]),('skills',[0,111,333,2029,2031])]:
        for seed in seeds:
            for arm,folder in inv[domain][seed].items():
                value=audit(domain,seed,arm,folder);results.append(value)
                print(json.dumps({k:v for k,v in value.items() if k not in ['tasks','parameters','terminal_phase_parameters','folder'] }),flush=True)
    write(D/'runtime_audit_round623.json',dict(at=time.time(),runs=results,
        interpretation='Request latency includes gateway and pool waiting. Output tokens/second includes prefill and queue time; it is not isolated decode throughput. Old and new seeds differ.'))


if __name__=='__main__':main()
