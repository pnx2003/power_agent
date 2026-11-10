"""Fresh public tool feedback for Claude Code, without verifier outcomes."""
import json
import re
from power_agent.clawarena_feedback_signal_round309 import tool_error as common_errors

CLAUDE_ERROR=re.compile(r'^(?:Error:|<tool_use_error>|File does not exist\.|File has not been read yet\.|Permission denied)',re.MULTILINE)
EXIT=re.compile(r'^Exit code:?\s*(-?\d+)\s*$',re.MULTILINE)

def tool_error(messages):
    errors=common_errors(messages)
    last=max((i for i,m in enumerate(messages) if m.get('role')=='assistant'),default=-1)
    for message in messages[last+1:]:
        if message.get('role')!='tool':continue
        content=message.get('content','')
        values=[content] if isinstance(content,str) else [p.get('text','') for p in content if isinstance(p,dict)]
        if message.get('is_error') is True:errors.append('Public tool result is_error=true')
        for text in values:
            match=CLAUDE_ERROR.search(text)
            if match:errors.append(text[match.start():match.start()+500])
            for exit_match in EXIT.finditer(text):
                if int(exit_match.group(1))!=0:errors.append(exit_match.group(0))
            try:decoded=json.loads(text)
            except (ValueError,TypeError):continue
            if isinstance(decoded,dict) and (decoded.get('is_error') is True or isinstance(decoded.get('exit_code'),int) and decoded['exit_code']!=0):
                errors.append('Public tool result: '+text[:500])
    return list(dict.fromkeys(errors))
