"""Stable identities and branch points for terminal-agent implementations."""

from __future__ import annotations

import hashlib
import json
import re


_OBSERVATION_COMMAND = re.compile(
    r"^(?:sudo\s+)?(?:"
    r"cat|head|tail|less|more|ls|pwd|stat|file|wc|du|"
    r"rg|grep|find|diff|cmp|readelf|objdump|nm|strings|"
    r"pytest|python(?:3)?\s+-m\s+(?:pytest|unittest)|"
    r"make\s+(?:test|check)|ctest|cargo\s+test|go\s+test|npm\s+test"
    r")\b",
    re.IGNORECASE,
)
_SETUP_COMMAND = re.compile(
    r"^(?:sudo\s+)?(?:apt(?:-get)?|apk|dnf|yum|pacman|pip(?:3)?|uv|conda|mamba|"
    r"npm|pnpm|yarn|cargo)\s+(?:install|add|sync|update)\b",
    re.IGNORECASE,
)
_MUTATION_MARKER = re.compile(
    r"(?:^|[;&|]\s*)(?:apply_patch|patch|git\s+apply|"
    r"sed\s+-i|perl\s+-pi|tee\b|touch\b|mkdir\b|rm\b|mv\b|cp\b|"
    r"install\s+-[A-Za-z]*[mDT]|(?:gcc|g\+\+|cc|c\+\+|clang|clang\+\+)\b[^\n]*\s-o\s)"
    r"|(?:^|[^<>])(?:>>?|<<?)\s*[^&]",
    re.IGNORECASE,
)


def normalize_command(command: str) -> str:
    """Remove inconsequential whitespace while preserving multiline payloads."""
    lines = [line.rstrip() for line in str(command).strip().splitlines()]
    if len(lines) <= 1:
        return " ".join((lines[0] if lines else "").split())
    return "\n".join(lines)


def is_observation_command(command: str) -> bool:
    """Whether a command only inspects or verifies an existing implementation."""
    normalized = normalize_command(command)
    if not normalized or _MUTATION_MARKER.search(normalized):
        return False
    return bool(_OBSERVATION_COMMAND.match(normalized))


def is_setup_command(command: str) -> bool:
    return bool(_SETUP_COMMAND.match(normalize_command(command)))


def is_material_command(command: str) -> bool:
    """Conservatively identify commands that commit to an implementation strategy."""
    normalized = normalize_command(command)
    if not normalized or is_observation_command(normalized) or is_setup_command(normalized):
        return False
    return bool(_MUTATION_MARKER.search(normalized))


def implementation_commands(turns) -> tuple[str, ...]:
    """Commands that define artifacts, excluding trailing inspection and completion."""
    material = []
    all_commands = []
    for turn in turns:
        for command in turn.commands:
            normalized = normalize_command(command.keystrokes)
            if not normalized:
                continue
            all_commands.append(normalized)
            if not is_observation_command(normalized) and not is_setup_command(normalized):
                material.append(normalized)
    selected = material or all_commands
    collapsed = []
    for command in selected:
        if not collapsed or collapsed[-1] != command:
            collapsed.append(command)
    return tuple(collapsed)


def candidate_fingerprint(turns) -> str:
    """Hash the implementation-producing action ledger, not verification chatter."""
    payload = json.dumps(implementation_commands(turns), ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def strategy_branch_point(turns, checkpoints) -> int:
    """Return the latest restorable boundary before the first material write."""
    first_material = 0
    for index, turn in enumerate(turns):
        if any(is_material_command(command.keystrokes) for command in turn.commands):
            first_material = index
            break
    else:
        first_material = 0
    restorable = [index for index in range(first_material + 1)
                  if index < len(checkpoints) and checkpoints[index].image is not None]
    return restorable[-1] if restorable else 0
