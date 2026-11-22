"""Actual public confirmation opportunities in the twenty fixed guide controls."""
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
from harbor.agents.terminus_2.terminus_2 import TerminusJSONPlainParser
from scripts.run_research_expanded_boundary import ROOT,MANIFEST


def gate_math():
    rng=np.random.default_rng(2026101301);maximum_identity=0.
    states=[(e,r0,r1) for e in [0,1] for r0 in [0,1] for r1 in [0,1] if e or r0==r1]
    for _ in range(1024):
        p=rng.dirichlet(np.ones(len(states)))
        advantage=sum(w*(r1-r0) for w,(e,r0,r1) in zip(p,states))
        conditional=sum(w*e*(r1-r0) for w,(e,r0,r1) in zip(p,states))
        upper=sum(w*e*(1-r0) for w,(e,r0,r1) in zip(p,states))
        lower=-sum(w*e*r0 for w,(e,r0,r1) in zip(p,states))
        maximum_identity=max(maximum_identity,abs(advantage-conditional))
        assert lower-1e-12<=advantage<=upper+1e-12
    return dict(passed=True,finite_cases=1024,maximum_identity_error=maximum_identity,
        statement='Under a common-prefix coupling where ungated paths stay identical, advantage=E[1_E(R_new-R_base)], bounded above byP(E,R_base=0) and below by-P(E,R_base=1). Costs after the gate belong inR_new, or are subtracted explicitly.',
        assumptions='Identical prefix law and state/resources before the first gate; no cross-trial interference. Real reruns may differ, so observed control counts do not form a hard upper bound on new-run scores.')


def main():
    manifest=json.loads(MANIFEST.read_text());jobs=[c['matched_guide_job'] for c in manifest['cells'] if c['arm']=='public_rrm_feedback']
    assert len(jobs)==len(set(jobs))==20
    parser=TerminusJSONPlainParser();records=[]
    for job in jobs:
        c=next(c for c in manifest['cells'] if c['job']==job and c['arm']=='guide')
        paths=list(Path(job).glob('*/agent/cumulative_mcmc_events.jsonl'));assert len(paths)==1
        events=[json.loads(line) for line in paths[0].read_text().splitlines()]
        samples=[r for r in events if r['event']=='sample'];claims=[];gates=[]
        for row in samples:
            parsed=parser.parse_response(row['response'])
            if parsed.error or not parsed.is_task_complete:continue
            claims.append(row['sample_id'])
            if row['pending_completion_before'] and not any(x.keystrokes.strip() for x in parsed.commands):
                gates.append(row['sample_id'])
        records.append(dict(job=job,task=c['task'],host=c['host'],seed=c['seed'],
            offline_verified_reward=c['result']['reward'],public_sample_count=len(samples),
            completion_claim_samples=claims,structural_confirmation_gate_samples=gates,
            structural_gate_seen=bool(gates),has_completion_claim=bool(claims),
            last_sample_timeout=bool(samples[-1]['timeout_occurred']) if samples else None))
    summary={str(reward):dict(total=sum(r['offline_verified_reward']==reward for r in records),
        with_structural_gate=sum(r['offline_verified_reward']==reward and r['structural_gate_seen'] for r in records),
        without_structural_gate=sum(r['offline_verified_reward']==reward and not r['structural_gate_seen'] for r in records),
        never_declared_complete=sum(r['offline_verified_reward']==reward and not r['has_completion_claim'] for r in records)) for reward in [0,1]}
    out=dict(at=datetime.now(timezone.utc).isoformat(),records=records,summary=summary,math=gate_math(),
        hidden_verifier_used_online=False,budget_eligibility_reconstructed=False,
        scope='Exact structural gate checks on fixed guide events, labels attached offline. Resource credit and different rerun histories can change actual intervention coverage. A late-only method cannot repair an unchanged ungated path under the stated coupling.')
    (ROOT/'artifacts/rrm_feedback_gate_coverage_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['at','summary','math']}),flush=True)


if __name__=='__main__':main()
