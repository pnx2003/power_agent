"""Frozen fourth PREACTION input; no fourth feedback, labels, or model calls.

Input is isolated before outcome joins. Tool names retain their actual semantics.
Tokenization never applies a whole-input prefix cut that can erase the candidate.
"""
import json
import re

NAMES = ('instruction', 'preceding_public_history', 'candidate_action')
CAPS = dict(instruction=2048, preceding_public_history=3072, candidate_action=2048)
TOTAL_CAP = 8192
HEADERS = dict(
    instruction='Original public instruction:\n',
    preceding_public_history='Actual preceding three assistant responses and corresponding public feedback, before the fourth action:\n',
    candidate_action='Fourth completed assistant action, not executed; actual tool calls and content:\n',
    candidate_reasoning='Actual fourth assistant reasoning, not executed evidence:\n')


def teacher_candidate_head(raw):
    """Parse the fourth original assistant only; never require tool feedback4."""
    if '</think>' in raw:
        reasoning, content = raw.split('</think>', 1)
        if reasoning.startswith('<think>'):
            reasoning = reasoning[len('<think>'):]
    else:
        reasoning, content = '', raw
    blocks = re.findall(r'<tool_call>(.*?)</tool_call>', content, re.S)
    if content.count('<tool_call>') != len(blocks) or content.count('</tool_call>') != len(blocks):
        raise ValueError('Incomplete original fourth tool_call; no repair')
    calls = []
    for block in blocks:
        function = re.fullmatch(r'\s*<function=([^>]+)>(.*?)</function>\s*', block, re.S)
        if function is None:
            raise ValueError('Unparseable original fourth function; no repair')
        arguments = {}
        body = function[2]
        parameters = list(re.finditer(r'<parameter=([^>]+)>(.*?)</parameter>', body, re.S))
        if re.sub(r'<parameter=[^>]+>.*?</parameter>', '', body, flags=re.S).strip():
            raise ValueError('Unparseable original fourth arguments; no repair')
        for parameter in parameters:
            if parameter[1] in arguments:
                raise ValueError('Duplicate original fourth parameter; no overwrite')
            arguments[parameter[1]] = parameter[2].strip()
        calls.append(dict(name=function[1], arguments=arguments))
    return dict(reasoning_content=reasoning, content=content, tool_calls=calls)


def sections(instruction, earlier_public_turns, candidate_head):
    """Exactly three recorded public exchanges and one unexecuted raw candidate.

    Earlier entries use assistant_raw/feedback_raw. Native adapters can serialize
    their actually recorded assistant and native terminal feedback in these fields;
    they must not relabel native keystrokes as persistent bash or invent exit codes.
    No metadata, span, source ID, reward, taskcomplete verification or future record
    is copied from arbitrary input dictionaries.
    """
    if len(earlier_public_turns) != 3:
        raise ValueError('Fourth PREACTION requires exactly three earlier public exchanges')
    history = [dict(assistant_raw=t['assistant_raw'], feedback_raw=t['feedback_raw'])
               for t in earlier_public_turns]
    # Top-level order is intentional: explicit actual calls first, then raw content.
    # Nested call JSON is canonical; the original content/XML is never rewritten.
    calls = json.dumps(candidate_head.get('tool_calls') or [], ensure_ascii=False, sort_keys=True)
    content = json.dumps(candidate_head.get('content') or '', ensure_ascii=False)
    body = '{"tool_calls": '+calls+', "content": '+content+'}'
    return dict(instruction=instruction.strip(),
                preceding_public_history=json.dumps(history,ensure_ascii=False,sort_keys=True),
                candidate_action=body,
                candidate_reasoning=candidate_head.get('reasoning_content') or '')


def input_ids(tokenizer, public_sections, caps=None, total_cap=TOTAL_CAP):
    """Instruction prefix, history suffix, then priority candidate body/reasoning.

    The candidate's 2048-token quota is independent of earlier segments. Its body
    uses quota first; real reasoning uses only the remaining space. Truncation can
    cut displayed JSON/XML or discard all reasoning; it is feature loss, never a
    repaired action or a claim of sufficient state. Full response stays archived.
    """
    caps = CAPS if caps is None else caps
    if caps != CAPS or total_cap != TOTAL_CAP:
        raise ValueError('Use the registered R31 caps; no runtime feature-grid')
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    ids, statistics = [], {}
    for name in NAMES[:2]:
        raw = encode(public_sections[name]); cap = caps[name]
        kept = raw[:cap] if name == 'instruction' else raw[-cap:]
        statistics[name] = dict(raw_tokens=len(raw), kept_tokens=len(kept),
                                truncated=len(raw)>cap,
                                retained_part='prefix' if name=='instruction' else 'latest_suffix')
        ids.extend(encode(HEADERS[name]));ids.extend(kept);ids.extend(encode('\n\n'))
    body = encode(public_sections['candidate_action'])
    reasoning = encode(public_sections['candidate_reasoning'])
    body_kept = body[:caps['candidate_action']]
    reasoning_kept = reasoning[:caps['candidate_action']-len(body_kept)]
    start = len(ids)
    ids.extend(encode(HEADERS['candidate_action']));ids.extend(body_kept)
    ids.extend(encode('\n\n'+HEADERS['candidate_reasoning']));ids.extend(reasoning_kept)
    ids.extend(encode('\n\n'))
    statistics['candidate_action'] = dict(raw_tokens=len(body)+len(reasoning),
        kept_tokens=len(body_kept)+len(reasoning_kept), body_raw_tokens=len(body),
        body_kept_tokens=len(body_kept),reasoning_raw_tokens=len(reasoning),
        reasoning_kept_tokens=len(reasoning_kept),truncated=len(body)>len(body_kept)
        or len(reasoning)>len(reasoning_kept),body_truncated=len(body)>len(body_kept),
        reasoning_truncated=len(reasoning)>len(reasoning_kept),
        candidate_segment_start=start,candidate_protected_from_global_prefix_cut=True)
    if len(ids)>total_cap:
        raise ValueError('Registered header overhead exceeds8192; do not truncate away fourth candidate')
    return ids, dict(segments=statistics,total_tokens=len(ids),global_truncated=False,
                     fourth_feedback_tokens=0,candidate_priority='actualcalls/rawcontent then actualreasoning')
