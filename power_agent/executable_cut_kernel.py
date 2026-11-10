"""Execution/write-aware auxiliary cuts; no correctness-dependent weights."""

import re

from power_agent.decision_cut_kernel import decision_cut_probabilities


# A cheap syntactic hint, not a shell interpreter or a claim of successful writes.
# Unrecognized writes still have execution-boundary and uniform support.
_WRITE_HINT = re.compile(
    r'(?<![<>=])>{1,2}(?![>=])\s*(?!&|/dev/null)(?:[\w./$~-]|[\"\'])'
    r'|\b(?:sed|perl)\s+(?:[^\n;]*\s)?-[^\s;]*i\b'
    r'|\b(?:apply_patch|patch|touch|mkdir|cp|mv|install|tee)\b'
    r'|\.(?:write_text|write_bytes|to_csv|to_json|save)\s*\('
    r'|\bopen\s*\([^\n]*?,\s*[\"\'][wax]'
)


def writes_artifact(commands):
    """Classify command text only; never consult a reward or verifier output."""
    return any(_WRITE_HINT.search(command) for command in commands)


def executable_cut_probabilities(cuts, total_tokens, base_logprobs,
                                 execution_boundaries, write_boundaries,
                                 windows=(2048, 8192, 32768),
                                 surprise_window=8192):
    """2% uniform, 28% recent, 20% execution, 20% writes, 30% surprisal.

    All historical restorable execution/write starts are eligible. An unfinished
    response start belongs to execution support, since its action is not known
    yet. Missing write support falls back to execution support, then uniform.
    Completed empty-command replies get no structural boundary mass. They retain
    full uniform support and may receive recent/surprisal mass. The caller must
    recompute this state-dependent law for the proposed state in MH.
    """
    law = decision_cut_probabilities(
        cuts, total_tokens, base_logprobs, execution_boundaries,
        windows, (.02, .28, .2, .3), surprise_window, boundary_limit=0)
    if not law:
        return law
    execution = sorted(set(execution_boundaries).intersection(law))
    writes = sorted(set(write_boundaries).intersection(execution))
    positions = writes or execution or cuts
    for cut in positions:
        law[cut] += .2 / len(positions)
    return law
