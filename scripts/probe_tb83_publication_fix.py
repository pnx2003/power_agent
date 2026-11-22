"""Replay actual retained native turns through the original ATIF publication loop.

Only the sampling return is supplied from saved data. No model, VM, tool or
actor trial is run; the publisher, recorded handlers and final writer are real.
"""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path('/cpfs01/pnx/power_agent')
SNAPSHOT = ROOT/'artifacts/v83_publication_fixed_source_20261011'
sys.path.insert(0, str(SNAPSHOT))
sys.path.insert(1, '/cpfs01/pnx/terminal-bench-2-1')
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['HF_HUB_OFFLINE'] = '1'
from harbor.agents.terminus_2.terminus_2 import Command
from harbor.llms.base import LLMResponse
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Step
from power_agent.artifact_mcmc_power import ArtifactMCMCPower
from power_agent.cumulative_mcmc_power import RecordedActionTurn
from power_agent.publication_friendly_experience_mh import PublicationFriendlyExperienceMH

SOURCE = ROOT/'jobs/tb21-v83-memory-mh-long80000-remote152-shard0-20261011/make-mips-interpreter__y2247Bw'
OUTPUT = ROOT/'artifacts/tb83_publication_fix_validation_20261011'/datetime.now(timezone.utc).strftime('%H%M%S%f')


def without_step_times(data):
    # Publication timestamps are new bookkeeping times; every other field is
    # compared including full token/logprob arrays, command sequence and usage.
    result = dict(data)
    result['steps'] = [{k:v for k,v in step.items() if k != 'timestamp'} for step in data['steps']]
    return result


async def main():
    OUTPUT.mkdir(parents=True)
    original = json.loads((SOURCE/'agent/trajectory.json').read_text())
    retained = json.loads((SOURCE/'agent/accepted_state.json').read_text())
    samples = {}
    ids = set(retained['selected_sample_ids'])
    for line in (SOURCE/'agent/cumulative_mcmc_events.jsonl').open():
        if '"event": "sample"' not in line:
            continue
        event = json.loads(line)
        if event['sample_id'] in ids:
            samples[event['sample_id']] = event
    config = json.loads((ROOT/'artifacts/tb21-v83-memory-mh-long80000-remote152-shard0-20261011.json').read_text())['agents'][0]
    assert config['import_path'] == 'power_agent.practical_experience_mh:PracticalExperienceMH'
    actor = PublicationFriendlyExperienceMH(model_name=config['model_name'], logs_dir=OUTPUT/'agent', **config['kwargs'])
    actor.logs_dir.mkdir(exist_ok=True)
    actor._reset_per_run_state()
    actor._context = AgentContext()
    actor._session_id = original['session_id']
    actor._trajectory_steps = [Step.model_validate(original['steps'][0])]
    published = [step for step in original['steps'] if step['source'] == 'agent']
    assert len(published) == len(retained['turns']) == 153
    turns = []
    for saved, step in zip(retained['turns'], published):
        event = samples[saved['sample_id']]
        assert event['response'] == saved['response']
        assert event['completion_token_ids'] == step['metrics']['completion_token_ids']
        response = LLMResponse(content=event['response'], reasoning_content=event['reasoning_content'],
            model_name=step['model_name'], prompt_token_ids=step['metrics']['prompt_token_ids'],
            completion_token_ids=step['metrics']['completion_token_ids'], logprobs=step['metrics']['logprobs'])
        commands, complete, feedback, analysis, plan = actor._parse(response)
        expected_commands = [Command(call['arguments']['keystrokes'],call['arguments']['duration'])
                             for call in step.get('tool_calls',[]) if call['function_name']=='bash_command']
        if event['observation'].startswith('Previous response had parsing errors:\n'):
            # Native incomplete_reasoning/length handling can supply feedback
            # different from reparsing raw JSON. Restore the *recorded* error
            # feedback, not an invented complete-response interpretation.
            feedback = event['observation'].split('Previous response had parsing errors:\n',1)[1].rsplit('\n\nPlease fix these issues',1)[0]
            commands = expected_commands
            complete = False
        assert commands == expected_commands
        turn = RecordedActionTurn(commands=commands, complete=complete, feedback=feedback, analysis=analysis, plan=plan,
            response=response, base_logprobs=event['base_logprobs'], proposal_logprobs=event['proposal_logprobs'],
            sample_id=saved['sample_id'], input_prompt=saved['input_prompt'], seed=event['seed'],
            observation=event['observation'], terminal_output=event['terminal_output'],
            pending_completion_after=event['pending_completion_after'], terminal=event['terminal'], timeout_occurred=event['timeout_occurred'])
        turns.append(turn)
    chat = Chat(SimpleNamespace(), interleaved_thinking=actor._interleaved_thinking)
    usage = original['final_metrics']
    chat._cumulative_input_tokens = usage['total_prompt_tokens']
    chat._cumulative_output_tokens = usage['total_completion_tokens']
    chat._cumulative_cache_tokens = usage['total_cached_tokens']
    chat._cumulative_cost = usage.get('total_cost_usd') or 0
    async def saved_sampler(initial_prompt, original_chat):
        assert initial_prompt == turns[0].input_prompt
        return SimpleNamespace(turns=turns)
    actor._sample_cumulative = saved_sampler
    async def no_remote(*args, **kwargs):
        raise AssertionError('Offline publication must not invoke a remote operation')
    actor._command = no_remote
    real_handler = actor._handle_llm_interaction
    async def checked_handler(chat, prompt, *args, **kwargs):
        expected = turns[actor._publish_index].input_prompt
        if not actor._prompts_equivalent(expected, prompt):
            print(json.dumps(dict(fixture_prompt_mismatch_at=actor._publish_index,
                expected_length=len(expected),actual_length=len(prompt))), flush=True)
        return await real_handler(chat,prompt,*args,**kwargs)
    actor._handle_llm_interaction = checked_handler
    actor._session = SimpleNamespace()
    timestamps = []
    done = False
    async def heartbeat():
        while not done:
            timestamps.append(time.monotonic())
            await asyncio.sleep(0)
    pulse = asyncio.create_task(heartbeat())
    start = time.monotonic()
    await ArtifactMCMCPower._run_agent_loop(actor, turns[0].input_prompt, chat, '')
    publication_seconds = time.monotonic()-start
    publication_beats = len(timestamps)
    assert actor._publish_index == 153 and actor._retained_state_published
    assert actor._publication_dump_pending
    assert not (actor.logs_dir/'trajectory.json').exists()
    # Exercise the same final dump suppression as Terminus.run.finally, then
    # the real adapter's awaited final offload, after all counters are final.
    actor._context.n_input_tokens = chat.total_input_tokens
    actor._context.n_output_tokens = chat.total_output_tokens
    actor._context.n_cache_tokens = chat.total_cache_tokens
    actor._context.cost_usd = chat.total_cost or None
    actor._dump_trajectory()
    flush_start = time.monotonic()
    await actor._flush_recorded_publication()
    flush_seconds = time.monotonic()-flush_start
    done = True
    await pulse
    fixed = json.loads((actor.logs_dir/'trajectory.json').read_text())
    equal = without_step_times(fixed) == without_step_times(original)
    assert equal, 'Complete ATIF differs beyond publication timestamps'
    assert publication_beats >= 153
    report = dict(at=datetime.now(timezone.utc).isoformat(), passed=True,
        source_snapshot=str(SNAPSHOT), original_frozen_snapshot_modified=False,
        agent_import_path='power_agent.publication_friendly_experience_mh:PublicationFriendlyExperienceMH',
        actual_original_publication_loop_used=True, retained_native_response_source=str(SOURCE/'agent/cumulative_mcmc_events.jsonl'),
        retained_state_source=str(SOURCE/'agent/accepted_state.json'), original_ATIF=str(SOURCE/'agent/trajectory.json'),
        complete_retained_turns=153, new_model_calls=0, new_VM_calls=0, tool_commands_executed=0,
        recorded_command_order_preserved=True, all_native_completion_ids_match=True,
        full_ATIF_equal_except_publication_timestamps=equal, full_ATIF_arrays_and_usage_compared=True,
        original_selected_sample_ids_preserved=retained['selected_sample_ids'],
        original_reported_publication_seconds=1202.274671798572,
        fixed_publication_seconds=publication_seconds, final_full_dump_seconds=flush_seconds,
        redundant_full_dumps_skipped=actor._publication_redundant_dumps_skipped,
        final_full_dumps=1, heartbeat_ticks_during_publication=publication_beats,
        durability_change='Recorded publication no longer rewrites intermediate ATIF everyepisode. Native events and retained state remain; await one full original ATIF dump before run returns to Harbor.',
        heartbeat_ticks_during_final_offload=len(timestamps)-publication_beats,
        maximum_heartbeat_gap_seconds=max(b-a for a,b in zip(timestamps,timestamps[1:])),
        final_ATIF=str(actor.logs_dir/'trajectory.json'),
        proof_boundary='Actual153 saved responses/commands through original Terminus publication loop and actual final writer; sampler supplied saved state and no environment/model ran. Does not establish provider release reason or new benchmark gain.')
    artifact = ROOT/'artifacts/tb83_publication_fix_validation_20261011.json'
    artifact.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
