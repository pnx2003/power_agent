"""Read only the first paid head's executed public feedback, not future turns."""
import json
from pathlib import Path
from scripts.read_public_progress_features import extract_progress

def read_first_paid_head_feedback(pair,role):
    source=Path(pair['source_directory']);branch=source if role==0 else source/'secondary'
    head=pair['heads'][role];raw=head['raw_response'];metadata=head['pre_tool_response_metadata']
    assert metadata['generation_status']=='complete'
    path=branch/'agent/cumulative_mcmc_events.jsonl'
    events=[json.loads(line)for line in path.read_text().splitlines()]
    samples=[e for e in events if e.get('event')=='sample']
    matched=[e for e in samples if e.get('response')==raw['content']
        and e.get('completion_token_ids')==raw['completion_token_ids']
        and e.get('context_budget')==metadata['context_budget']]
    if len(matched)!=1:raise ValueError('First head native event is missing or ambiguous')
    event=matched[0]
    assert samples[0]==event and event['sample_id']==1 and event.get('action_interrupted',False)is False
    if role==0:
        commands_path=branch/'agent/trajectory.json'
        trajectory=json.loads(commands_path.read_text())
        steps=[step for step in trajectory['steps']if step.get('source')=='agent'
            and step.get('metrics',{}).get('completion_token_ids')==raw['completion_token_ids']]
        assert len(steps)==1
        step=steps[0]
        observations=[item['content']for item in step.get('observation',{}).get('results',[])]
        assert observations==[event['observation']]
        commands=[]
        for call in step.get('tool_calls',[]):
            assert call['function_name']=='bash_command'
            arguments=call['arguments']
            commands.append(dict(keystrokes=arguments['keystrokes'],duration_sec=arguments['duration']))
    else:
        commands_path=branch/'public-history.json'
        first=json.loads(commands_path.read_text())[0]
        assert first['response']['content']==raw['content']
        assert first['response']['completion_token_ids']==raw['completion_token_ids']
        assert first['observation']==event['observation'] and first['sample_id']==1
        commands=first['commands']
    # Actual native parsed tool records and public observation, no next response,
    # accepted final-state metrics, final outputs or verifier fields.
    turn=dict(commands=commands,observation=event['observation'],
        pending_completion_after=event['pending_completion_after'],terminal=event['terminal'],
        timeout_occurred=event['timeout_occurred'])
    progress=extract_progress([turn],{},event['pending_completion_after'])
    progress={key:value for key,value in progress.items()if not key.startswith('current_')and key!='pending_completion_before'}
    progress['pending_completion_after_first_head']=event['pending_completion_after']
    shared=pair['selection_time_resources'];budget=shared['branch_resource_states'][role]
    costs=[h['paid_returned_tokens']for h in pair['heads']]
    assert shared['prefix_used_tokens']==0
    assert shared['original_token_limit']-sum(costs)==shared['common_remaining_tokens']==budget['remaining']
    assert budget['used']==costs[role] and budget['limit']==budget['used']+budget['remaining']
    return dict(feature_id=pair['feature_id']+f'/publicfeedback/K1/role{role}',
        parent_pair_feature_id=pair['feature_id'],task=pair['task'],group=pair['public_instruction_group'],
        model=pair['model'],resource_stratum=pair['resource_stratum'],branch_role=role,
        boundary='After first already-paid head tools, before any next response',
        planned_task_weight=1/8,planned_branch_weight=1/16,progress=progress,
        public_first_turn=turn,
        resources=dict(original_total_limit=shared['original_token_limit'],head_costs=costs,
            own_charged_tokens_at_K1=costs[role],common_remaining_tokens=budget['remaining'],
            own_absolute_returned_limit=budget['limit'],remaining_seconds=None,
            before_head_tools_common_remaining_seconds_upper_bound=shared['common_remaining_seconds'],
            original_absolute_deadline=shared['common_absolute_deadline'],
            exact_K1_monotonic_capture=None,actual_first_post_tool_UTC_timestamp=event['timestamp'],
            no_next_response_cost_or_observation_used=True,tool_walltime_not_zero_imputed=True),
        source_event_file=str(path),executed_commands_source=str(commands_path),
        source_match=dict(raw_head_content=True,native_completion_ids=True,explicit_context_budget=True,
            first_native_sample=True,actual_observation_equal=True,actual_tool_records=True),
        target_scope='Recorded pi_H continuation after own first tool execution with common b0 tokens and own original time trajectory; auxiliary after-both grading. Not an implemented simultaneous K1 choice or solo deployment law.')
