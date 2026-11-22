"""Recover actual public messages by stable tool IDs across SDK compaction."""
import copy
import json


def identity(message):
    role=message.get('role')
    if role=='tool' and message.get('tool_call_id'):return ('tool',message['tool_call_id'])
    if role=='assistant' and message.get('tool_calls'):
        return ('assistant',tuple(c['id'] for c in message['tool_calls']))
    return (role,json.dumps(message.get('content'),sort_keys=True,ensure_ascii=False))


class PublicHistory:
    def __init__(self):self.messages=[];self.restorations=0;self.branches=0

    def reconcile(self,messages):
        incoming=copy.deepcopy(messages)
        if not self.messages:
            self.messages=incoming;return incoming,False
        old=[identity(m) for m in self.messages];new=[identity(m) for m in incoming]
        shared=0
        while shared<min(len(old),len(new)) and old[shared]==new[shared]:shared+=1
        if shared==len(old):
            self.messages=incoming;return incoming,False
        # A truncated suffix still carries real call IDs. Restore only the
        # actual prefix recorded before its first surviving assistant/tool.
        anchors=[(i,k) for i,k in enumerate(new) if k[0] in ('assistant','tool') and k in old]
        if anchors:
            i,k=anchors[0];at=old.index(k)
            if at>i:
                restored=copy.deepcopy(self.messages[:at])+incoming[i:]
                prior=[identity(m) for m in restored]
                branch=prior[:len(old)]!=old and len(restored)<len(self.messages)
                self.restorations+=1;self.messages=restored
                return restored,branch
        # A genuinely rewritten/forked conversation is a new controller
        # episode, never completed with observations from another branch.
        self.branches+=1;self.messages=incoming
        return incoming,True
