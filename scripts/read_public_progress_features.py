"""Outcome-independent public-prefix reader; no actor, encoder or classifier.

Command families and output cues are lexical observations, not execution or
correctness certificates. Inputs are immutable pre-tool snapshots only.
"""
import json
import re
from pathlib import Path

COMMAND_PATTERNS = {
    'inspect': r'(?:^|[;&|]\s*)(?:ls|cat|head|tail|sed|grep|find|file|stat)\b',
    'build': r'(?:^|[;&|]\s*)(?:make|gcc|g\+\+|clang|cmake|ninja)\b',
    'test_runner': r'\b(?:pytest|unittest|ctest|cargo test|go test)\b',
    'execute_relative_binary': r'(?:^|[;&|]\s*)\./[^\s]+',
    'git': r'\bgit\s+(?:log|show|bisect|checkout|status|diff|branch|config|stash|reset|commit)\b',
    'package': r'\b(?:pip(?:3)?\s+(?:install|show)|apt(?:-get)?\s+install|npm\s+install)\b',
    'write_intent': r'(?:\bsed\s+-i\b|\bcat\s*>|\btee\s+|\.write(?:_text|_bytes)?\s*\()',
    'ocr': r'\btesseract\b',
    'interrupt': r'\bC-c\b',
}
OUTPUT_PATTERNS = {
    'missing_file': r'(?:No such file or directory|cannot access .*No such file)',
    'command_not_found': r'(?:command not found|: not found)',
    'python_traceback': r'^Traceback \(most recent call last\):',
    'python_exception': r'^(?:ModuleNotFoundError|ImportError|AttributeError|TypeError|ValueError|NameError):',
    'access_or_ownership_problem': r'(?:Permission denied|dubious ownership)',
    'build_error': r'(?:fatal error:|undefined reference|make(?:\[\d+\])?: \*\*\*|error: .*not declared)',
    'git_checkout_blocked': r'^(?:error: Your local changes .*overwritten|Please commit your changes or stash|Aborting$)',
    'test_summary_pass': r'\b\d+ passed\b',
    'test_summary_fail': r'\b\d+ (?:failed|errors?)\b',
    'package_installed': r'^Successfully installed\b',
    'ocr_offset_payload': r'^FATAL_OFFSET:',
}

def output_lines(observation):
    # Exclude tmux prompt+command echoes, preserving actual visible payload.
    # Multi-line pasted code/source can remain, so all counters retain "cue" semantics.
    return [line for line in observation.splitlines()
            if line.strip() and line.strip() != 'New Terminal Output:'
            and not re.match(r'^(?:root|user|[A-Za-z_][\w-]*)@[^\s]+[#\$] ', line)]

def parse_current(raw):
    try:
        value = json.loads(raw.get('content', ''))
        return value if isinstance(value, dict) else None
    except (ValueError, TypeError):
        return None

def extract_progress(history, raw, pending_before=None):
    commands = [c for turn in history for c in turn.get('commands', [])]
    texts = [str(c.get('keystrokes', '')) for c in commands]
    payloads = [output_lines(str(t.get('observation', ''))) for t in history]
    output = '\n'.join(line for lines in payloads for line in lines)
    current = parse_current(raw)
    result = dict(completed_tool_batches=sum(any(str(c.get('keystrokes','')).strip()
        for c in t.get('commands', [])) for t in history), retained_turns=len(history),
        executed_command_records=len(commands), executed_command_chars=sum(map(len,texts)),
        observation_chars=sum(len(str(t.get('observation',''))) for t in history),
        observation_payload_lines=sum(map(len,payloads)),
        actual_timeout_turns=sum(t.get('timeout_occurred') is True for t in history),
        actual_pending_completion_turns=sum(t.get('pending_completion_after') is True for t in history),
        actual_terminal_turns=sum(t.get('terminal') is True for t in history),
        pending_completion_before=pending_before,
        requested_command_wait_seconds=sum(float(c.get('duration_sec', c.get('duration', 0))) for c in commands),
        command_family_counts={name:sum(bool(re.search(pattern,t,re.M)) for t in texts)
                               for name,pattern in COMMAND_PATTERNS.items()},
        observed_output_cue_counts={name:len(re.findall(pattern,output,re.M))
                                   for name,pattern in OUTPUT_PATTERNS.items()},
        current_complete_content_json_decoded=current is not None,
        current_proposed_command_count=len(current.get('commands', [])) if current is not None else None,
        current_declared_task_complete=current.get('task_complete', False) if current is not None else None,
        current_response_returned_tokens=raw.get('usage', {}).get('completion_tokens'),
        current_proposed_tools_already_executed=False,
        actual_command_exit_codes=None, actual_CPU_seconds=None,
        current_local_test_success_certified=None, artifact_correctness_certified=None)
    result['last_observed_output_cue_counts'] = {name:len(re.findall(pattern,'\n'.join(payloads[-1]) if payloads else '',re.M))
                                               for name,pattern in OUTPUT_PATTERNS.items()}
    return result

def controller_features(controller):
    if not controller:
        return None
    state = controller.get('prefix_state', {})
    counts = list(state.get('loop_counts', {}).values())
    return dict(limits=controller.get('limits'), meaningful_actions=state.get('meaningful_actions'),
        empty_polls=state.get('empty_polls'), loop_stop=state.get('loop_stop'),
        max_repeat_count=max(counts) if counts else 0, public_reviews=state.get('public_reviews'),
        mh_timeouts=state.get('mh_timeouts'), repair_rounds_used=state.get('repair_rounds_used'))

def read_midpoint_pair(directory, task, model):
    """Read two immutable public midprefixes and RPC-ledgers, no outcome fields.

    This version supports initial checkpoint P=0, as recorded in actual config;
    it never assumes a future arbitrary-prefix collector has zero prefix cost.
    """
    directory = Path(directory)
    config = json.loads((directory/'collection-config.json').read_text())
    kwargs = config['agent']['kwargs']
    assert kwargs['collection_capture_batches'] == 0 and kwargs['midpoint_barrier_enabled']
    total = kwargs['total_token_limit']
    prefixes = [json.loads((directory/f'midpoint-prefix-{role}.json').read_text()) for role in (0,1)]
    charges = [json.loads((directory/f'midpoint-charges-{role}.json').read_text()) for role in (0,1)]
    common = total - sum(c['used'] for c in charges)
    assert common > 0
    rows = []
    for role,(prefix,charge) in enumerate(zip(prefixes,charges)):
        assert prefix['branch_role'] == role == charge['branch_role']
        assert prefix['branch_used_tokens'] == charge['used'] and not prefix['hidden_verifier_read']
        assert charge['current_raw_response'] == prefix['current_raw_response']
        progress = extract_progress(prefix['input_public_history'],prefix['current_raw_response'],prefix['pending_completion_before'])
        assert progress['completed_tool_batches'] == prefix['boundary_action_batches'] == 4
        raw = prefix['current_raw_response']
        assert raw.get('extra',{}).get('generation_status') == 'complete'
        arrival = prefix['arrival_monotonic'];deadline = prefix['absolute_deadline']
        rows.append(dict(feature_id=f'mid-c19-{model}-role{role}',task=task,
            model=config['agent']['model_name'].removeprefix('openai/'),prior_role=model,resource_stratum='L8192_piM',
            branch_role=role,boundary=4,source_snapshot=str(directory/f'midpoint-prefix-{role}.json'),
            source_charge_snapshot=str(directory/f'midpoint-charges-{role}.json'),progress=progress,
            resources=dict(original_total_limit=total,prefix_used_tokens=0,actual_branch_used=charge['used'],
                bridge_tokens_spent=prefix['bridge_returned_tokens'], bridge_absolute_limit=charge['limit'],
                bridge_remaining_at_capture=charge['limit']-charge['used'],
                target_common_remaining_tokens=common,target_branch_absolute_limit=charge['used']+common,
                capture_remaining_seconds=max(0.,deadline-charge['captured_monotonic']),
                arrival_remaining_seconds=max(0.,deadline-arrival), common_commit_remaining_seconds=None,
                public_capture_to_pause_seconds=arrival-charge['captured_monotonic'],
                CPU_limit_from_predeclared_native_profile=1,memory_limit_bytes=2147483648,
                controller=controller_features(prefix['controller_resources'])),
            target_scope='pi_M, both-branch costs paid, common midpoint token remainder, auxiliary after-both grading; actual shared deadline. Commit/wait latency not reconstructed from prefix.',
            planned_task_weight=1/8,planned_branch_weight=1/16))
    return rows

SCHEMA = dict(schema='public-progress-observables-v1', history_allowlist=['commands.keystrokes','commands.duration_sec',
    'observation','pending_completion_after','terminal','timeout_occurred'],
    current_allowlist=['content for command intent only','usage.completion_tokens','extra.generation_status'],
    resource_allowlist=['immutable returned tokens/deadline/controller/native HostConfig limits'],
    command_patterns=COMMAND_PATTERNS,output_cue_patterns=OUTPUT_PATTERNS,
    unsupported=['Exact per-command exit status','Actual CPU/runtime utilization','Unobserved filesystem artifact state',
        'Correctness inferred from command intent or output cue','Hidden/official test results as features',
        'Solo deployment continuation value or fair-cost gain'],
    restrictions=['No outcome-fitted feature selection','No classifier or thresholds','Keep priors/resource strata separate',
        'Fixed whole-task weights, missing prefixes null, no available-row renormalization'])
