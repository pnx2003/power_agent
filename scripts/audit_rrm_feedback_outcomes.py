"""Completed-model ledgers, public intervention actions and prefix comparability."""
from datetime import datetime,timezone
import json
from pathlib import Path
import re

from harbor.agents.terminus_2.terminus_2 import TerminusJSONPlainParser
from scripts.run_research_expanded_boundary import ROOT,MANIFEST


def samples(cell):
    path=next(Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
    return [json.loads(line) for line in path.read_text().splitlines()]


def canonical_input(text):
    return re.sub(r'root@[0-9a-f]+(?=:[^\n]*#)','root@<container>',text)


def main():
    manifest=json.loads(MANIFEST.read_text());cells=[c for c in manifest['cells'] if c['arm']=='public_rrm_feedback']
    assert len(cells)==20 and all(c.get('result') for c in cells)
    parser=TerminusJSONPlainParser();records=[]
    for cell in cells:
        guide=next(c for c in manifest['cells'] if c['job']==cell['matched_guide_job'])
        events=samples(cell);control=samples(guide)
        first=next(r for r in events if r['event']=='sample');first_control=next(r for r in control if r['event']=='sample')
        summary=next(r for r in reversed(events) if r['event']=='public_rrm_feedback_summary')
        ledger=summary['generation_ledger'];total=sum(ledger[k] for k in ['incumbent_generated_tokens','proposal_generated_tokens','critic_generated_tokens'])
        assert total==summary['returned_output_tokens']==cell['result']['n_output_tokens']
        returned=[r for r in events if r['event']=='public_rrm_returned']
        proposals=[r for r in events if r['event']=='public_rrm_feedback_proposal_returned']
        critic_output=sum(r['usage']['completion_tokens'] for r in returned)
        critic_input=sum(r['usage']['prompt_tokens'] for r in returned)
        assert critic_output==summary['critic_generated_tokens']==ledger['critic_generated_tokens']
        parsed=[parser.parse_response(r['response_content']) for r in proposals if r['selected']]
        with_commands=any(not r.error and any(c.keystrokes.strip() for c in r.commands) for r in parsed)
        primary=parser.parse_response(first['response']);baseline=parser.parse_response(first_control['response'])
        row=dict(task=cell['task'],host=cell['host'],seed=cell['seed'],method_job=cell['job'],guide_job=guide['job'],
            method_reward=cell['result']['reward'],guide_reward=guide['result']['reward'],
            critic_requests=summary['critic_requests'],critic_output_tokens=critic_output,critic_input_tokens=critic_input,
            actor_output_tokens=total-critic_output,total_output_tokens=total,generation_ledger=ledger,
            invalid_returned_critics=sum(not r['valid'] for r in returned),
            selected_feedback_proposals=sum(r['selected'] for r in proposals),
            feedback_proposal_executed_commands=with_commands,
            initial_user_input_exactly_equal=first['input_prompt']==first_control['input_prompt'],
            initial_user_input_equal_after_hostname_normalization=canonical_input(first['input_prompt'])==canonical_input(first_control['input_prompt']),
            first_response_exactly_equal=first['response']==first_control['response'],
            first_executed_commands_equal=[c.keystrokes for c in primary.commands]==[c.keystrokes for c in baseline.commands],
            unreturned_usage_unknown_events=sum(bool(r.get('unreturned_usage_unknown')) for r in events),
            ledger_verified=True,critic_cache_status='Not reported by the local OpenAI endpoint;zero is a placeholder.')
        records.append(row)
    out=dict(at=datetime.now(timezone.utc).isoformat(),records=records,completed_ledger_checks=len(records),
        total_critic_output_tokens=sum(r['critic_output_tokens'] for r in records),
        total_critic_input_tokens=sum(r['critic_input_tokens'] for r in records),
        trials_with_critic=sum(r['critic_requests']>0 for r in records),
        trials_with_feedback_commands=sum(r['feedback_proposal_executed_commands'] for r in records),
        invalid_returned_critics=sum(r['invalid_returned_critics'] for r in records),
        exact_initial_inputs=sum(r['initial_user_input_exactly_equal'] for r in records),
        normalized_initial_inputs=sum(r['initial_user_input_equal_after_hostname_normalization'] for r in records),
        exact_first_responses=sum(r['first_response_exactly_equal'] for r in records),
        identical_first_command_sets=sum(r['first_executed_commands_equal'] for r in records),
        gains=sum(r['method_reward']==1 and r['guide_reward']==0 for r in records),
        losses=sum(r['method_reward']==0 and r['guide_reward']==1 for r in records),
        hidden_reward_used_online=False,exact_common_prefix_coupling_verified=False,
        scope='Same task/model/host/seed/config controls, different fresh environment identities and realized trajectories. These are repeated development outcomes, not counterfactual rewards from a shared realized state. Causal gate bounds do not imply a hard empirical score ceiling.')
    (ROOT/'artifacts/rrm_feedback_outcome_audit_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='records'}),flush=True)


if __name__=='__main__':main()
