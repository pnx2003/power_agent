"""Same structural public schema for teacher and native first responses.

Tool names retain real semantics: terminal keystrokes are not claimed to be
persistent-bash executions. No observations, membership or trial IDs rendered.
"""
import json

HEADERS = dict(instruction='Original public instruction:\n',
               initial_head='First assistant response before any tool execution:\n')


def teacher_head(message):
    return dict(reasoning_content=message.get('reasoning_content') or '',
                content=message.get('content') or '',
                tool_calls=[dict(name=c['function']['name'], arguments=c['function']['arguments'])
                            for c in (message.get('tool_calls') or [])])


def native_head(response, parsed_public_payload=None):
    raw = response if isinstance(response, dict) else vars(response)
    content = raw.get('content') or ''
    if parsed_public_payload is None:
        # Use the actual already-parsed public payload online if provided. No
        # repairs, completions, extra model call or hidden observations here.
        parsed_public_payload = json.loads(content)
    commands = parsed_public_payload.get('commands') or []
    calls = []
    for command in commands:
        if isinstance(command, str):
            text, duration = command, None
        else:
            text = command.get('keystrokes') or ''
            duration = command.get('duration_sec', command.get('duration'))
        calls.append(dict(name='terminal_keystrokes',
                          arguments=dict(command=text, duration_sec=duration)))
    return dict(reasoning_content=raw.get('reasoning_content') or '',
                content=content, tool_calls=calls)


def sections(instruction, head):
    return dict(instruction=instruction.strip(),
                initial_head=json.dumps(head, ensure_ascii=False, sort_keys=True))


def input_ids(tokenizer, public_sections, caps):
    ids, stats = [], {}
    for name in ['instruction', 'initial_head']:
        raw = tokenizer.encode(public_sections[name], add_special_tokens=False)
        kept = raw[:caps[name]]
        stats[name] = dict(raw_tokens=len(raw), kept_tokens=len(kept), truncated=len(raw)>caps[name])
        ids.extend(tokenizer.encode(HEADERS[name], add_special_tokens=False))
        ids.extend(kept)
        ids.extend(tokenizer.encode('\n\n', add_special_tokens=False))
    return ids, stats
