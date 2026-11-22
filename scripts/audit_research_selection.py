"""Offline mechanism and verifier-integrity audit; no actor export or fitting."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scripts.analyze_v68_results import result_metadata

ROOT=Path('/cpfs01/pnx/power_agent')
MANIFESTS=['research_value_mh_v1_launch_20261011',
           'research_action_boundary_v2_launch_20261011',
           'research_expanded_boundary_launch_20261011']


def distribution(values):
    if not values:return dict(n=0)
    return dict(n=len(values),mean=float(np.mean(values)),
        percentiles=np.quantile(values,[0,.25,.5,.75,1]).tolist())


def verifier_audit(result):
    directory=Path(result['result']).parent/'verifier'
    path=directory/'test-stdout.txt'
    if not path.exists():return dict(status='missing_verifier_log')
    content=path.read_text()
    driver_errors=content.count('Failed to create driver or process file:')
    driver_unavailable=content.count('Unable to obtain driver for chrome')
    remote_disconnected='RemoteDisconnected' in content or 'Remote end closed connection' in content
    network_failure=('download_attack_vectors' in content and remote_disconnected)
    summary=[line[:300] for line in content.splitlines()
             if line.startswith(('PASSED ','FAILED ','ERROR '))]
    # The stock HTML verifier returns False after driver creation failure,
    # so its XSS test may pass without exercising any browser. Preserve raw
    # reward and flag both apparent successes and failures as compromised.
    compromised=bool(driver_errors or driver_unavailable or network_failure)
    return dict(status='infrastructure_compromised' if compromised else 'no_detected_infrastructure_error',
        raw_reward=result['reward'],driver_creation_error_messages=driver_errors,
        unavailable_driver_messages=driver_unavailable,
        external_attack_vector_download_failure=network_failure,
        stock_browser_test_may_be_vacuous=bool(driver_errors),test_summary=summary,
        path=str(path),limitations='A clean log is not proof of complete verifier validity. '
            'Infrastructure errors do not erase independently observed contract failures.')


def mechanism(job):
    paths=list(Path(job).glob('*/agent/cumulative_mcmc_events.jsonl'))
    if not paths:return dict(events={})
    counts=Counter(); proposals=[]; scores=[]; density=[]
    for line in paths[-1].open():
        name=line.split('"',4)[3];counts[name]+=1
        if name not in ['action_boundary_proposal','public_value_scored','original_reference_density_comparison']:continue
        row=json.loads(line)
        if name=='action_boundary_proposal':proposals.append(row)
        elif name=='public_value_scored':scores.append(row['value'])
        else:density.append(row)
    accepted=[r for r in proposals if r['accepted']]
    return dict(events=dict(counts),critic_value=distribution(scores),
        completed_comparisons=len(proposals),accepted=len(accepted),
        proposal_wall_sec=sum(r['proposal_wall_seconds'] for r in proposals),
        generated_proposal_tokens=sum(r['proposed_tokens'] for r in proposals),
        proposed_value_gap=distribution([r['proposed_value']-r['current_value'] for r in proposals]),
        accepted_value_gap=distribution([r['proposed_value']-r['current_value'] for r in accepted]),
        total_accepted_proxy_gain=sum(r['proposed_value']-r['current_value'] for r in accepted),
        proposal_rejection_count=counts['action_boundary_proposal_rejected'],
        protected_boundary_count=counts['action_boundary_protected'],
        density_comparisons=len(density),
        critic_score_semantics='canonical_pair_preference' if counts['pair_preference_comparison'] else 'unary_success_proxy',
        acceptance_log_ratio=distribution([r['log_acceptance_ratio'] for r in proposals]),
        interpretation='Proxy gains follow selection and are not true causal reward gains. '
            'These statistics exclude incomplete or invalid proposal token costs; full result usage is authoritative.')


def main():
    rows=[]
    for stem in MANIFESTS:
        manifest=json.loads((ROOT/'artifacts'/(stem+'.json')).read_text())
        for cell in manifest['cells']:
            paths=list(Path(cell['job']).glob('*/result.json'))
            if not paths:continue
            result=max((result_metadata(p) for p in paths),key=lambda r:r['finished_at'] or '')
            rows.append(dict(experiment=stem,host=cell['host'],task=cell['task'],arm=cell['arm'],
                seed=cell['seed'],result=result,verifier=verifier_audit(result),
                mechanism=mechanism(cell['job'])))
    references=[]
    for reference in json.loads((ROOT/'artifacts/reusable_base_inventory_20261011.json').read_text())['selected_references']:
        references.append(dict(model=reference['model'],task=reference['task'],
            result=reference['result'],verifier=verifier_audit(reference['result']),
            strict_match=False))
    compromised=[dict(task=r['task'],arm=r['arm'],host=r['host'],raw_reward=r['result']['reward'],
        verifier=r['verifier']) for r in rows if r['verifier']['status']=='infrastructure_compromised']
    report=dict(at=datetime.now(timezone.utc).isoformat(),offline_only=True,actor_export=False,
        completed_attempts=len(rows),distinct_tasks=sorted({r['task'] for r in rows}),
        compromised_verifier_attempts=compromised,records=rows,historical_references=references,
        interpretation='Raw benchmark rewards are preserved. Any integrity-screened comparison '
            'must exclude BOTH arms of a compromised pair and report exclusions; it does not '
            'replace full planned-trial success rates. No held-out gain claim.')
    output=ROOT/'artifacts/research_selection_audit_20261011.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(output),completed_attempts=len(rows),
        compromised=len(compromised),compromised_raw_passes=sum(r['raw_reward']==1 for r in compromised),
        historical_compromised=[r['task'] for r in references if r['verifier']['status']=='infrastructure_compromised'])))


if __name__=='__main__':main()
