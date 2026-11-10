"""A visible-repeat penalty for agent trajectories, independent of task rewards.

This is a transcript heuristic, not proof that all filesystem/process state is
unchanged. It uses existing idle-checkpoint evidence; it never replays commands.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace

REPETITION_POLICY = "visible_idle_cycles_v1"
REPETITION_POLICY_V2 = "visible_progress_v2"
MAX_CYCLE_TURNS = 4
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_PROMPT = re.compile(r"^[\w.-]+@[\w.-]+:[^\n]*?[#$](?:\s|$)")
_POLL = re.compile(r"^(?:sleep|wait|watch|tail|ps|pgrep|top|htop|nvidia-smi)(?:\s|$)")
_EDIT = re.compile(
    r"(?:^|[;\n])\s*(?:apply_patch|patch|tee|rm|mv|cp|touch|mkdir)(?:\s|$)"
    r"|\bsed\s+-\S*i|\bgit\s+(?:apply|checkout|reset)\b"
    r"|(?<![\d&])>{1,2}\s*(?!&)[/\w.'\"]"
)


@dataclass(frozen=True)
class RepetitionStep:
    sample_id: int
    commands: tuple[str, ...]
    output: str
    cwd_before: str
    cwd_after: str
    idle_before: bool
    idle_after: bool
    timed_out: bool = False
    complete: bool = False


def _signature(step: RepetitionStep):
    commands = tuple(command.strip() for command in step.commands)
    if (not step.idle_before or not step.idle_after or step.timed_out or step.complete
            or not commands or not any(commands)
            or step.cwd_before != step.cwd_after):
        return None
    if any(_POLL.match(command) or _EDIT.search(command) for command in commands):
        return None
    # Remove display wrappers only. Keep error text, numbers, timings and file
    # contents: a changed observation must not become an identical observation.
    lines = _ANSI.sub("", step.output).replace("\r\n", "\n").splitlines()
    output = "\n".join(line.rstrip() for line in lines
                       if line.strip() and line.strip() != "New Terminal Output:"
                       and not _PROMPT.match(line))
    if not output or "truncat" in output.lower():
        return None
    return commands, output, step.cwd_before


def repetition_matches(steps: list[RepetitionStep]) -> list[dict]:
    """Count repeated turns in adjacent identical cycles of one to four turns.

An edit, busy step, wait, changed output or unknown checkpoint breaks matching.
The full retained history is supplied on every call, so shared prefixes and
rejected branches cannot contaminate one another's repeat counts.
"""
    signatures = [_signature(step) for step in steps]
    matches = {}
    for end in range(1, len(steps) + 1):
        for period in range(1, min(MAX_CYCLE_TURNS, end // 2) + 1):
            latest = signatures[end - period:end]
            previous = signatures[end - 2 * period:end - period]
            if None in latest or latest != previous:
                continue
            for index in range(end - period, end):
                matches.setdefault(index, {
                    "sample_id": steps[index].sample_id,
                    "previous_sample_id": steps[index - period].sample_id,
                    "period": period,
                })
            break
    return [matches[index] for index in sorted(matches)]


def repetition_adjustment(penalty: float, current_count: int, proposed_count: int) -> float:
    """Additional log MH ratio for target p**alpha * exp(-penalty * repeats)."""
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("repetition_penalty must be finite and nonnegative")
    return penalty * (current_count - proposed_count)


def repetition_matches_v2(steps: list[RepetitionStep]) -> list[dict]:
    """Add persistent errors and idle polls; never punish a live process wait.

    This is a progress heuristic, not a state-equivalence or task-success gate.
    Only timing display fields are normalized; answer values remain literal.
    Two attempts at fixing an error and the normal completion confirmation are
    allowed before a recurring identical observation receives a penalty.
    """
    normalized = [replace(step, output=re.sub(
        r'\bin \d+(?:\.\d+)?s\b', 'in <duration>s', step.output)) for step in steps]
    matches = {match['sample_id']: match for match in repetition_matches(normalized)}
    signatures = []
    for index, step in enumerate(normalized):
        signature = None
        if step.idle_before and step.idle_after and not step.timed_out and step.cwd_before == step.cwd_after:
            output = '\n'.join(line.strip() for line in _ANSI.sub('', step.output).splitlines()
                               if line.strip() and not _PROMPT.match(line)
                               and line.strip() not in {'New Terminal Output:', 'Current Terminal Screen:'})
            errors = [line for line in output.splitlines() if re.search(
                r'(?:\b[A-Za-z]+Error:|\berror:|^FAILED\b|Permission denied|command not found)', line)]
            commands = [command.strip() for command in step.commands if command.strip()]
            if errors:
                signature = ('persistent_error', tuple(errors[-3:]), step.cwd_after)
            elif output and step.complete:
                signature = ('repeated_completion', output, step.cwd_after)
            elif output and (not commands or all(_POLL.match(command) for command in commands)):
                signature = ('idle_poll_without_new_output', output, step.cwd_after)
        signatures.append(signature)
        if signature is None:
            continue
        previous = [i for i in range(max(0, index - 8), index) if signatures[i] == signature]
        if len(previous) >= 2:
            matches.setdefault(step.sample_id, dict(
                sample_id=step.sample_id, previous_sample_id=steps[previous[-1]].sample_id,
                period=index - previous[-1], reason=signature[0]))
    return [matches[step.sample_id] for step in steps if step.sample_id in matches]


def logged_repetition_steps(sample_ids, samples, checkpoints, root_cwd=None):
    """Adapt recorded v20/new events to the same detector used by the live agent.

Older root events omit cwd; their first step has unknown input state and is not
counted. No task files or verifier results are read.
"""
    steps = []
    cwd, idle = root_cwd, root_cwd is not None
    for sample_id in sample_ids:
        sample = samples[sample_id]
        try:
            response = json.loads(sample['response'])
        except json.JSONDecodeError:
            response = {}
        checkpoint = checkpoints.get(sample_id, {})
        next_cwd = checkpoint.get('cwd', cwd)
        next_idle = checkpoint.get('event') == 'checkpoint_saved'
        steps.append(RepetitionStep(
            sample_id=sample_id,
            commands=tuple(c['keystrokes'] for c in response.get('commands', [])),
            output=sample.get('terminal_output', ''),
            cwd_before=cwd or '', cwd_after=next_cwd or '',
            idle_before=idle, idle_after=next_idle,
            timed_out=sample.get('timeout_occurred', False),
            complete=sample.get('terminal', False) or sample.get('pending_completion_after', False),
        ))
        cwd, idle = next_cwd, next_idle
    return steps
