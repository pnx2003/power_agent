"""Read-only checks of recorded native context and one-pair collection metadata."""
import argparse,json
from pathlib import Path

def native_prefix(response):
    ids=response.get('prompt_token_ids')
    if not isinstance(ids,list):return None
    context=(response.get('extra') or {}).get('context_budget',{})
    n=context.get('continuation_prefix_tokens')
    if not isinstance(n,int) or isinstance(n,bool) or not 0<=n<=len(ids):return None
    return ids[:-n] if n else ids

def main(directory):
    manifest=json.loads((directory/'collection.json').read_text())
    report=dict(task_split=manifest['task_split'],fit_allowed=manifest['fit_allowed'],
        status=manifest['status'],original_token_limit=manifest.get('original_token_limit'),
        prefix_used_tokens=manifest.get('prefix_used_tokens'),
        original_deadline=manifest.get('original_deadline'),
        native_context_claim=False,common_physical_state_claim=False,
        context_ids_scope='Actual client request context IDs; not provider-confirmed internal model state')
    prefix_path=manifest.get('public_prefix_path');secondary_path=manifest.get('secondary_public_history')
    if prefix_path and secondary_path and Path(secondary_path).exists():
        prefix=json.loads(Path(prefix_path).read_text())['turns']
        secondary=json.loads(Path(secondary_path).read_text())
        count=len(prefix)
        report['secondary_prefix_deep_value_equal']=secondary[:count]==prefix
        suffix=secondary[count:]
        report['secondary_completed_suffix_turns']=len(suffix)
        if suffix:
            report['secondary_first_suffix_prompt']=suffix[0]['input_prompt']
            response=suffix[0]['response'];ids=native_prefix(response)
            report['secondary_first_native_base_prompt_tokens']=len(ids) if ids else None
            trajectory_path=directory/'agent/trajectory.json'
            if trajectory_path.exists():
                data=json.loads(trajectory_path.read_text());agents=[s for s in data['steps'] if s['source']=='agent']
                if len(agents)>count:
                    first=agents[count];metrics=first.get('metrics') or {}
                    direct=metrics.get('prompt_token_ids');extra=metrics.get('extra') or {}
                    if direct is None:direct=extra.get('prompt_token_ids')
                    context=extra.get('context_budget') or {}
                    event_source=directory/'agent/cumulative_mcmc_events.jsonl'
                    state_source=directory/'agent/accepted_state.json'
                    if 'continuation_prefix_tokens' not in context and event_source.exists() and state_source.exists():
                        retained=json.loads(state_source.read_text())
                        selected=retained['selected_sample_ids']
                        expected_id=selected[count] if len(selected)>count else None
                        samples=[e for line in event_source.read_text().splitlines() if (e:=json.loads(line)).get('event')=='sample' and e.get('sample_id')==expected_id]
                        # ATIF message is parsed analysis/plan, not the native raw
                        # JSON response. Align retained raw content and actual
                        # completion IDs; never infer context from parsed prose.
                        retained_turn=retained['turns'][count]
                        matching=[e for e in samples if e.get('response')==retained_turn.get('response') and e.get('completion_token_ids')==metrics.get('completion_token_ids')]
                        if matching:
                            context=matching[-1].get('context_budget') or {}
                            report['primary_context_budget_source']='Recorded matching native sample event; final retained sample ID, exact retained raw content and actual published completion IDs aligned'
                    primary_ids=native_prefix(dict(prompt_token_ids=direct,extra=dict(context_budget=context)))
                    report['primary_first_native_base_prompt_tokens']=len(primary_ids) if primary_ids else None
                    report['primary_partial_prefix_length_recorded']=primary_ids is not None
                    report['secondary_partial_prefix_length_recorded']=ids is not None
                    report['actual_native_base_context_equal']=ids==primary_ids if ids is not None and primary_ids is not None and report['primary_partial_prefix_length_recorded'] else None
                    report['native_context_claim']=bool(report['actual_native_base_context_equal'])
                    report['primary_native_context_note']='Use actual recorded client request context IDs only; strip explicitly declared, valid continuation-prefix length on both sides. These IDs do not attest provider-internal state. No earlier-chunk input record is fabricated.'
    report['binary_labels_do_not_estimate_exact_Q']=True
    report['official_verifier_readback']={}
    for name,base in (('primary',directory),('secondary',directory/'secondary')):
        stdout=base/'verifier/test-stdout.txt'
        reward=base/'verifier/reward.txt'
        report['official_verifier_readback'][name]=dict(stdout_path=str(stdout),stdout_present=stdout.exists(),
            pytest_four_passed=stdout.exists() and '4 passed' in stdout.read_text(),
            reward_path=str(reward),reward_text=reward.read_text().strip() if reward.exists() else None)
    x=(manifest.get('primary_verifier_result') or {}).get('rewards',{}).get('reward')
    y=(manifest.get('secondary_verifier_result') or {}).get('rewards',{}).get('reward')
    report['paired_outcome_T']=y-x if x is not None and y is not None else None
    report['labels_not_allowed_for_TB89_critic_fit']=not report['fit_allowed']
    out=directory/'collection-readback-audit.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    main(parser.parse_args().directory)
