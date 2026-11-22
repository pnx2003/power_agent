"""First-response feedback text, preserving teacher/native tool semantics."""
import json
from scripts.tmax_source_ratio_public_renderer import HEADERS as INITIAL_HEADERS, native_head

HEADERS = dict(INITIAL_HEADERS,
    first_action_feedback='Actual immediately corresponding first-response feedback (execution or explicit harness rejection):\n')
NAMES = ('instruction', 'initial_head', 'first_action_feedback')


def input_ids(tokenizer, public_sections, caps, total_cap=8192):
    ids, stats = [], {}
    for name in NAMES:
        raw = tokenizer.encode(public_sections[name], add_special_tokens=False)
        kept = raw[:caps[name]]
        stats[name] = dict(raw_tokens=len(raw), segment_kept_tokens=len(kept),
                           truncated=len(raw)>caps[name])
        ids.extend(tokenizer.encode(HEADERS[name], add_special_tokens=False))
        segment_start = len(ids)
        ids.extend(kept)
        stats[name]['final_kept_tokens'] = max(0, min(len(kept), total_cap-segment_start))
        stats[name]['global_truncated'] = stats[name]['final_kept_tokens'] < len(kept)
        ids.extend(tokenizer.encode('\n\n', add_special_tokens=False))
    before_global_cap = len(ids)
    return ids[:total_cap], dict(segments=stats, pre_global_cap_tokens=before_global_cap,
                                global_truncated=before_global_cap>total_cap,
                                total_tokens=min(before_global_cap, total_cap))


def native_sections(instruction, response, first_public_turn, parsed_public_payload=None):
    """Future-only schema, no model/tool/reward calls; one actual recorded turn.

    Native observations aggregate a keystroke batch. Do not manufacture a
    per-command output or bash exit code from this aggregate terminal text.
    """
    actual = dict(content=first_public_turn['observation'],
                  feedback_role='native_terminal_batch_observation',
                  observed_command_batch=first_public_turn['commands'],
                  pending_completion_after=first_public_turn['pending_completion_after'],
                  terminal=first_public_turn['terminal'], timeout_occurred=first_public_turn['timeout_occurred'])
    return dict(instruction=instruction.strip(),
                initial_head=json.dumps(native_head(response, parsed_public_payload), ensure_ascii=False, sort_keys=True),
                first_action_feedback=json.dumps([actual], ensure_ascii=False, sort_keys=True))
