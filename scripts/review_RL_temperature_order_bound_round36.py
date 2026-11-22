"""Observed one-token rank reversals exclude positive temperature-only fitting."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

ROOT = Path('/cpfs01/pnx/power_agent')
DIRECTORY = ROOT / 'artifacts/rl_full_vocab_next_token_diagnostic_midpoint_v2_round34_20261012'


def probabilities(logits):
    x = logits.astype(np.float64)
    p = np.exp(x - x.max())
    return p / p.sum()


def main():
    roles = {role: [json.loads(line) for line in (DIRECTORY / (role + '_full_vocab_targets.jsonl')).read_text().splitlines()]
        for role in ['published_start', 'RL500']}
    rows = []
    for initial, RL in zip(roles['published_start'], roles['RL500'], strict=True):
        if (initial['fragment'], initial['member'], initial['record_index']) != (RL['fragment'], RL['member'], RL['record_index']):
            raise ValueError('Different source identity')
        a = next(t for t in initial['targets'] if t['segment'] == 'reasoning')
        b = next(t for t in RL['targets'] if t['segment'] == 'reasoning')
        if not a['available']:
            rows.append(dict(task=initial['canonical_group'], available=False)); continue
        p = probabilities(np.load(a['raw_logits']))
        q = probabilities(np.load(b['raw_logits']))
        i, j = int(np.argmax(p)), int(np.argmax(q))
        gap = float(q[j] - q[i]) if i != j else 0.
        assert p[i] >= p[j] and gap >= 0
        rows.append(dict(task=initial['canonical_group'], available=True,
            initial_argmax_id=i, RL_argmax_id=j, distinct_argmax=i != j,
            initial_prob_at_initial_top=float(p[i]), initial_prob_at_RL_top=float(p[j]),
            RL_prob_at_initial_top=float(q[i]), RL_prob_at_RL_top=float(q[j]),
            all_positive_temperature_family_TV_lower_bound=gap/2))
    available = [row for row in rows if row['available']]
    result = dict(at=datetime.now(timezone.utc).isoformat(), passed=True, exploratory_after_R34=True,
        rows=rows, reasoning_positions=len(available), absent_reasoning_positions=16-len(available),
        observed_top1_reversals=sum(row['distinct_argmax'] for row in available),
        equal_task_positive_temperature_TV_lower_bound=float(np.mean([r['all_positive_temperature_family_TV_lower_bound'] for r in available])),
        maximum_task_positive_temperature_TV_lower_bound=max(r['all_positive_temperature_family_TV_lower_bound'] for r in available),
        proof=['For beta>0, r_beta(v|h)=p(v|h)^beta/sum(p^beta) preserves every pairwise ordering at this same fixed h.',
            'If p_i>=p_j but q_j>q_i, every r_beta has r_i>=r_j. Triangle inequality gives TV(r_beta,q)>= (q_j-q_i)/2.',
            'The reported bound uses the observed initial top and RL top only; it is a lower bound, not a fitted best temperature or exact minimum.',
            'dH(r_beta)/d beta=-beta Var_(r_beta)(log p)<=0. Entropy shrinkage alone therefore does not identify the changed token modes.'],
        caveats=['This tests positive temperature-only NEXT-TOKEN distributions at fixed observed histories, not all samplers or RL reward improvement.',
            'Whole-sequence/prefix probability power can alter first-token marginal ordering through tail normalizers; this theorem does not exclude it.',
            'Opening words/format may account for reversals. No semantic strategy or trajectory distribution identification follows.',
            'Public starting checkpoint is not byte-proven historical trainer step0; compare the actual reviewed public artifacts only.'],
        GPU_API_VM_download_fit_calls=0)
    path = ROOT / 'artifacts/RL_next_token_temperature_order_bound_round36_20261012.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ['rows', 'proof', 'caveats']}))


if __name__ == '__main__':
    main()
