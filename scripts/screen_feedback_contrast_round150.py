"""Fixed local zero traces: contrast fresh feedback against a neutral user turn.

The complete preceding chat and exact unfinished response prefix are retained.
Only the first decision of a noninitial reply is eligible. All other logged
decisions remain in the likelihood ratio with an identity policy update.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from tokenizers import Tokenizer
from research.sampling.power_sampling import render_qwen_chat
from power_agent.incremental_mcmc_power_smc import DualLogprobProposalLLM
from power_agent.biased_anchor_features_round141 import variable_anchor_features
from power_agent.context_contrast_round145 import contrast_target
from power_agent.off_policy_value_screen_round140 import evaluate_trace
from scripts.shared_endpoint_actor_reservations import acquire, release

ART = ROOT / 'artifacts'
DEST = ART / 'feedback_first_boundary_screen_round150_20261016'
SOURCE = ART / 'context_contrast_screen_round145_20261016'
API = 'http://127.0.0.1:18610/v1'
NEUTRAL = 'Continue solving the original task.'


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def prepare():
    DEST.mkdir(exist_ok=True)
    protocol_path = DEST / 'protocol.json'
    if protocol_path.exists():
        return json.loads(protocol_path.read_text())
    source = json.loads((SOURCE / 'protocol.json').read_text())
    tokenizer = Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json')
    trajectories = []
    cases = []
    checks = []
    for trajectory in source['trajectories']:
        path = Path(trajectory['outcome'])
        outcome = json.loads(path.read_text())
        if outcome['endpoint'] != API:
            continue
        directory = path.parent / 'agent'
        events = list(lines(directory / 'cumulative_mcmc_events.jsonl'))
        root = next(e for e in events if e.get('event') == 'root_snapshot')
        samples = {e['sample_id']: e for e in events if e.get('event') == 'sample'}
        accepted = json.loads((directory / 'accepted_state.json').read_text())['turns']
        steps = list(lines(directory / 'online_value_steps.jsonl'))
        if len(steps) != len(trajectory['case_ids']):
            raise ValueError('Frozen trace length differs')
        chunks = []
        latest = None
        for response in lines(path.parent / 'physical-rpc.jsonl'):
            if (response.get('requested_output') or 0) > 0:
                latest = response['usage']
            elif response.get('requested_output') == 0 and 'rows' in response['usage']:
                chunks.append(latest)
        ids = []
        for index, (source_id, step) in enumerate(zip(trajectory['case_ids'], steps, strict=True)):
            generation = step['generation']
            case = source['cases'][source_id]
            current = dict(source_case_id=source_id, task=trajectory['task'], generation=generation,
                           offset=step['offset'], anchors=case['anchors'], probabilities=case['probabilities'],
                           old_critic_values=case['old_critic_values'], selected_index=case['selected_index'],
                           eligible=step['offset'] == 256 and generation > 1)
            if current['eligible']:
                chunk = chunks[index]
                prefix = [row[1] for row in chunk['output_token_logprobs']]
                if len(prefix) != 256 or prefix[-64:] != step['prefix_tail_ids']:
                    raise ValueError('First-decision native prefix does not match wire')
                prior = [turn for turn in accepted if turn['sample_id'] < generation]
                if not prior:
                    raise ValueError('Noninitial generation has no accepted prior history')
                messages = list(root['initial_messages'])
                for turn in prior:
                    earlier = samples[turn['sample_id']]
                    messages.extend([dict(role='user', content=earlier['input_prompt']),
                                     dict(role='assistant', content=earlier['response'])])
                sample = samples.get(generation)
                original_prompt = sample['input_prompt'] if sample else prior[-1]['observation']
                original_ids = tokenizer.encode(render_qwen_chat(messages + [dict(role='user', content=original_prompt)]), add_special_tokens=False).ids
                original_ids, removed = DualLogprobProposalLLM._fit_prompt_ids(original_ids, context_limit=262144, max_new_tokens=80000)
                if len(original_ids) != chunk['prompt_tokens']:
                    raise ValueError(('Native prompt reconstruction mismatch', trajectory['task'], generation,
                                      len(original_ids), chunk['prompt_tokens']))
                if sample is not None and sample['completion_token_ids'][:256] != prefix:
                    raise ValueError('Published initial native prefix differs from wire')
                weak_ids = tokenizer.encode(render_qwen_chat(messages + [dict(role='user', content=NEUTRAL)]), add_special_tokens=False).ids
                weak_ids, weak_removed = DualLogprobProposalLLM._fit_prompt_ids(weak_ids, context_limit=262144, max_new_tokens=80000)
                current.update(weak_context_ids=weak_ids + prefix,
                               original_native_prompt_length=len(original_ids), original_prompt_removed=removed,
                               weak_prompt_removed=weak_removed, published=sample is not None)
                checks.append(dict(task=trajectory['task'], generation=generation, source_case_id=source_id,
                                   native_prompt_length_verified=True, native_prefix_ids_verified=True,
                                   published=sample is not None))
            ids.append(len(cases))
            cases.append(current)
        trajectories.append(dict(task=trajectory['task'], reward=trajectory['reward'], outcome=trajectory['outcome'], case_ids=ids))
    protocol = dict(registered_at=datetime.now(timezone.utc).isoformat(), source=str(SOURCE / 'protocol.json'),
                    source_fixed_cohort_at=source['registered_at'], cases=cases, trajectories=trajectories,
                    endpoint=API, neutral_current_user_prompt=NEUTRAL, clip=2., primary_alpha=1.,
                    selection='All local127.0.0.1 trajectories in the already fixed50 zero cohort. Eligibility is exactly generation>1 and offset256; no outcome, return length or phase-based selection.',
                    policy='One first-boundary update per noninitial reply, q proportional to p*exp(clipped centered log(p_full/p_no_latest_feedback)). Native outside-support and stopping mass retained prospectively; current clipped-zero logging law is separately identified.',
                    weak_view='Full prior chat plus neutral user turn plus the exact256-token unfinished prefix. No current sampled token, later tail, future output or official grade enters the view.',
                    transport='Uniform positive bias100 on current anchors, one unused generated token per scored prefix. No custom logit processor, arbitrary specified-token query or alternative student continuation.',
                    scope='Exploratory after inspecting failures of short-context contrast. Exact KL-regularized score objective is not success-Q; all old logged decisions remain in OPE including unpublished replies.',
                    prospective_reply_cap=80000, original_timeouts_and_resources_unchanged=True)
    save(DEST / 'native_context_reconstruction.json', dict(cases_checked=len(checks), checks=checks,
         scope='All eligible original prompt lengths and native256 output IDs checked before any new score calls. Exact original input bytes were not historically recorded.'))
    save(protocol_path, protocol)
    return protocol


def analyze(protocol):
    estimates_by_alpha = {}
    for alpha in [0., .01, .05, .1, .25, .5, 1.]:
        estimates = []
        for trajectory in protocol['trajectories']:
            decisions = []
            for case_id in trajectory['case_ids']:
                case = protocol['cases'][case_id]
                p = case['probabilities']
                scores, target = [0.] * len(p), p
                if case['eligible']:
                    features = json.loads((DEST / f'{case_id}.json').read_text())['features']
                    scores, target = contrast_target(p, features, case['anchors'])
                decisions.append(dict(probabilities=p, values=scores, target_probabilities=target,
                                      control_values=case['old_critic_values'], selected_index=case['selected_index']))
            estimates.append(dict(task=trajectory['task'], reward=trajectory['reward'],
                                  **evaluate_trace(decisions, trajectory['reward'], alpha=alpha)))
        estimates_by_alpha[alpha] = estimates
    n = len(protocol['trajectories'])
    draws = np.random.default_rng(2026101600).integers(n, size=(4000, n))
    def summary(values):
        a = np.asarray(values)
        return dict(mean=float(a.mean()), task_bootstrap_95_interval=np.quantile(a[draws].mean(axis=1), [.025, .975]).tolist())
    curves = []
    for alpha, estimates in estimates_by_alpha.items():
        weights = np.array([e['weight'] for e in estimates])
        curves.append(dict(alpha=alpha, ordinary_IS=summary([e['ordinary_IS_difference'] for e in estimates]),
                           DR=summary([e['DR_difference'] for e in estimates]),
                           effective_sample_size=float(weights.sum()**2 / (weights @ weights)),
                           mean_weight=float(weights.mean()), maximum_weight=float(weights.max())))
    records = estimates_by_alpha[1.]
    result = dict(at=datetime.now(timezone.utc).isoformat(), complete=True, trajectories=n, sites=len(protocol['cases']),
                  score_sites=sum(c['eligible'] for c in protocol['cases']), curves=curves,
                  gradients={key: summary([e[key] for e in records]) for key in ['gradient_raw', 'gradient_state_baseline', 'gradient_DR']},
                  records=records, online_deployed=False,
                  deployment_screen='No support for deployment on this evidence: both primary IS and DR are negative, with intervals crossing zero. This does not prove a negative population effect.',
                  limitations=['Fixed completed-only local cohort with shared seeds. Exploratory and historically exposed; no fresh native-control improvement claim.',
                               'Likelihood ratios refer to the clipped-zero policy retaining its historical query costs. Prospective single-update resource law differs.',
                               'Neither density sensitivity to current feedback nor a positive off-policy estimate proves true continuation-action values.',
                               'All alpha values and estimators are retained; no outcome-based seed/task selection or winning estimate used as proof.'])
    save(DEST / 'analysis.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))
    return result


async def collect():
    protocol = prepare()
    state_path = DEST / 'state.json'
    old = json.loads(state_path.read_text()) if state_path.exists() else {}
    costs = old.get('costs') or dict(requests=0, responses=0, known_input_tokens=0, known_output_tokens=0)
    eligible = [(i, c) for i, c in enumerate(protocol['cases']) if c['eligible']]
    state = dict(pid=os.getpid(), phase='waiting_one_local_slot', planned=len(eligible), completed=0, costs=costs)
    save(state_path, state)
    claim = None
    while claim is None:
        claim = acquire(API, 1, 'feedback-contrast-first-boundary-round150', 'prefix-policy-diagnostic')
        if claim is None:
            await asyncio.sleep(3)
    state['phase'] = 'scoring_fixed_weak_views'
    save(state_path, state)
    try:
        pending = []
        for case_id, case in eligible:
            if (DEST / f'{case_id}.json').exists():
                state['completed'] += 1
            else:
                pending.append((case_id, case))
        async with httpx.AsyncClient(trust_env=False, timeout=120.) as client:
            for start in range(0, len(pending), 4):
                batch = pending[start:start + 4]
                def record(event):
                    if event['event'] == 'request':
                        costs['requests'] += 1
                    else:
                        costs['responses'] += 1
                        costs['known_input_tokens'] += sum(m['prompt_tokens'] for m in event['usage'])
                        costs['known_output_tokens'] += sum(m['completion_tokens'] for m in event['usage'])
                    with (DEST / 'physical-rpc.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(case_ids=[i for i, _ in batch], **event)) + '\n')
                    save(state_path, state)
                features, _ = await variable_anchor_features(client, API, [c['weak_context_ids'] for _, c in batch],
                                                             [c['anchors'] for _, c in batch], record=record)
                for (case_id, _), values in zip(batch, features, strict=True):
                    save(DEST / f'{case_id}.json', dict(case_id=case_id, features=values))
                state['completed'] += len(batch)
                save(state_path, state)
        state['phase'] = 'complete'
        save(state_path, state)
        analyze(protocol)
    except BaseException as error:
        state.update(phase='error', error=dict(type=type(error).__name__, message=str(error)))
        save(state_path, state)
        raise
    finally:
        release(claim['token'], 'fixed_feedback_contrast_finished')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        protocol = prepare()
        print(json.dumps(dict(trajectories=len(protocol['trajectories']), sites=len(protocol['cases']),
                              score_sites=sum(c['eligible'] for c in protocol['cases']))))
    elif args.analyze:
        analyze(prepare())
    else:
        asyncio.run(collect())
