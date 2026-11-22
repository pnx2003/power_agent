"""Posthoc phase-local OPE using the fixed50 traces, with pre-token masks."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from power_agent.context_contrast_round145 import contrast_target
from power_agent.off_policy_value_screen_round140 import evaluate_trace

ART = ROOT / 'artifacts'
SOURCE = ART / 'context_contrast_screen_round145_20261016'
CLOSE = 248069


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def phases_from_wire(directory, steps):
    """A critic response belongs to the last native chunk before that decision.

    Native chunks stop before every locally chosen token. Track closing tags
    in those chunks and in *earlier* selected tokens. Never use the current
    selected token or a future suffix to determine the current phase.
    """
    phases = []
    seen_close = defaultdict(bool)
    last_native = None
    for response in lines(directory / 'physical-rpc.jsonl'):
        usage = response['usage']
        if (response.get('requested_output') or 0) > 0:
            last_native = usage
        elif response.get('requested_output') == 0 and 'rows' in usage:
            if len(phases) == len(steps):
                break  # A received critic response can precede an interrupted emit.
            step = steps[len(phases)]
            generation = step['generation']
            ids = [row[1] for row in last_native['output_token_logprobs']]
            if len(ids) != 256:
                raise ValueError(('Unexpected native chunk width', generation, step['offset'], len(ids)))
            seen_close[generation] |= CLOSE in ids
            phases.append('action' if seen_close[generation] else 'thinking')
            seen_close[generation] |= step['selected_token'] == CLOSE
    if len(phases) != len(steps):
        raise ValueError(('Missing native/critic link', len(phases), len(steps)))
    samples = {e['sample_id']: e for e in lines(directory / 'agent/cumulative_mcmc_events.jsonl')
               if e.get('event') == 'sample'}
    checked = 0
    for step, phase in zip(steps, phases, strict=True):
        sample = samples.get(step['generation'])
        if sample is None:
            continue
        prefix = sample['completion_token_ids'][:step['offset']]
        expected = 'action' if CLOSE in prefix else 'thinking'
        if expected != phase:
            raise ValueError(('Published phase mismatch', step['generation'], step['offset'], expected, phase))
        checked += 1
    return phases, checked


def main():
    protocol = json.loads((SOURCE / 'protocol.json').read_text())
    phase_counts = Counter()
    episodes = []
    checked = 0
    for trajectory in protocol['trajectories']:
        directory = Path(trajectory['outcome']).parent
        steps = list(lines(directory / 'agent/online_value_steps.jsonl'))
        if len(steps) != len(trajectory['case_ids']):
            raise ValueError('Frozen trajectory identity/length changed')
        phases, n = phases_from_wire(directory, steps)
        checked += n
        decisions = []
        for case_id, step, phase in zip(trajectory['case_ids'], steps, phases, strict=True):
            case = protocol['cases'][case_id]
            if step['candidate_token_ids'] != case['anchors'] or step['selected_index'] != case['selected_index']:
                raise ValueError('Frozen candidate/action mismatch')
            features = json.loads((SOURCE / (str(case_id) + '.json')).read_text())['features']
            scores, target = contrast_target(case['probabilities'], features, case['anchors'])
            decisions.append(dict(probabilities=case['probabilities'], values=scores, target_probabilities=target,
                                  control_values=case['old_critic_values'], selected_index=case['selected_index'],
                                  phase=phase))
            phase_counts[phase] += 1
        episodes.append(dict(task=trajectory['task'], reward=trajectory['reward'], decisions=decisions))
    n = len(episodes)
    draws = np.random.default_rng(2026101600).integers(n, size=(4000, n))

    def summary(values):
        values = np.array(values)
        return dict(mean=float(values.mean()), task_bootstrap_95_interval=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())

    results = {}
    trace_estimates = {}
    for mode in ['all', 'thinking', 'action']:
        traces = []
        for episode in episodes:
            decisions = []
            for decision in episode['decisions']:
                modified = dict(decision)
                if mode != 'all' and mode != decision['phase']:
                    modified['target_probabilities'] = decision['probabilities']
                decisions.append(modified)
            traces.append(dict(task=episode['task'], reward=episode['reward'], decisions=decisions))
        curves = []
        for alpha in [0., .01, .05, .1, .25, .5, 1.]:
            estimates = [evaluate_trace(e['decisions'], e['reward'], kind='exponential', strength=1., alpha=alpha) for e in traces]
            weights = np.array([e['weight'] for e in estimates])
            curves.append(dict(alpha=alpha,
                               ordinary_IS=summary([e['ordinary_IS_difference'] for e in estimates]),
                               DR=summary([e['DR_difference'] for e in estimates]),
                               effective_sample_size=float(weights.sum()**2 / (weights @ weights)),
                               mean_weight=float(weights.mean()), maximum_weight=float(weights.max())))
            if alpha == 1.:
                gradients = {key: summary([e[key] for e in estimates]) for key in ['gradient_raw', 'gradient_state_baseline', 'gradient_DR']}
                trace_estimates[mode] = estimates
        results[mode] = dict(curves=curves, gradients=gradients)
    original = json.loads((SOURCE / 'analysis.json').read_text())
    for current, previous in zip(results['all']['curves'], original['curves'], strict=True):
        if not np.isclose(current['DR']['mean'], previous['DR']['mean'], rtol=0., atol=1e-12):
            raise ValueError('All-phase replay does not match original fixed analysis')
    gradient_errors = {
        key: max(abs(a[key] - t[key] - b[key]) for a, t, b in zip(
            trace_estimates['all'], trace_estimates['thinking'], trace_estimates['action'], strict=True))
        for key in ['gradient_raw', 'gradient_state_baseline', 'gradient_DR']
    }
    if max(gradient_errors.values()) > 1e-10:
        raise ValueError(('Phase derivatives do not partition the all-phase derivative', gradient_errors))
    result = dict(at=datetime.now(timezone.utc).isoformat(), trajectories=n, sites=sum(phase_counts.values()),
                  phase_counts=dict(phase_counts), published_prefix_phase_checks=checked, all_phase_original_replay=True,
                  trajectory_gradient_partition_checks=n, gradient_partition_max_abs_errors=gradient_errors,
                  results=results, new_model_calls=0, deployed=False,
                  deployment_decision='No phase variant certified: raw and control-adjusted estimates disagree, intervals cross zero, and logged/native resource contracts differ.',
                  scope='Posthoc mathematical diagnostic after inspecting one online contrast failure. Every fixed50 case is retained, including unpublished replies; phase mask uses only pre-decision history.',
                  identity='At alpha=0 the directional derivative is additive over predictable phase masks: E[R sum_t 1{phase_t=k}(q(a_t|h_t)/p(a_t|h_t)-1)]. Restricting a phase does not guarantee a positive covariance with true continuation value.',
                  limitations=['Completed-only50 original zero trajectories; shared seed and differing tasks. This is not an independent or native-control efficacy certificate.',
                               'Three phase variants and the full alpha grid are reported; no positive estimate is silently selected as a proven method.',
                               'The logging policy is clipped top8 with original critic overhead. A new phase-gated critic could have different resource transitions, invalidating direct performance transfer.',
                               'Bootstrap intervals are exploratory and not adjusted for testing several variants. No reruns or policy changes follow automatically.'])
    path = ART / 'context_contrast_phase_screen_round148_20261016.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2) + '\n')
    temp.replace(path)
    print(json.dumps({k: v for k, v in result.items() if k != 'results'}, indent=2))
    for mode, estimates in results.items():
        print(mode, json.dumps(dict(primary=estimates['curves'][-1], gradients=estimates['gradients']), indent=2))
    return result


if __name__ == '__main__':
    main()
