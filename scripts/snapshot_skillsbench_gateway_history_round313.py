"""Recover exact prior assistant replies from recorded transport responses."""
import json
from pathlib import Path

D=Path('/cpfs01/pnx/power_agent/artifacts/skillsbench_official_round312_20261019')


def snapshot():
    groups={};responses=0
    for path in (D/'transport').rglob('*.response.json'):
        record=json.loads(path.read_text())
        if record['status']!=200:continue
        body=record['body']
        if body.lstrip().startswith('{'):
            response=json.loads(body)
        else:
            response=None
            for line in body.splitlines():
                if line.startswith('data: {'):
                    event=json.loads(line[6:])
                    if event.get('type') in ('response.completed','response.incomplete'):response=event['response']
            if response is None:continue
        if 'choices' in response:
            message=response['choices'][0]['message']
            ids=[c['id'] for c in message.get('tool_calls') or []]
            remembered=dict(content=message.get('content'),reasoning_content=message.get('reasoning_content'))
        else:
            output=response.get('output',[])
            ids=[item['call_id'] for item in output if item['type']=='function_call']
            content=''.join(part['text'] for item in output if item['type']=='message' for part in item.get('content',[]) if part['type']=='output_text')
            reasoning=''.join(part['text'] for item in output if item['type']=='reasoning' for part in item.get('summary',[]) if part['type']=='summary_text')
            remembered=dict(content=content or None,reasoning_content=reasoning or None)
        if not ids:continue
        request_path=path.with_name(path.name.replace('.response.json','.request.json'))
        try:request=json.loads(request_path.read_text())
        except json.JSONDecodeError:
            # One interrupted audit write has an empty first filesystem block.
            # Its exact reply is intact and appears in the next full input history.
            request=None
            for candidate in path.parent.glob('*.request.json'):
                raw=candidate.read_text()
                if not any(call_id in raw for call_id in ids):continue
                try:request=json.loads(raw)
                except json.JSONDecodeError:continue
                print('Recovered reply task from subsequent history:',path.name,flush=True)
                break
            if request is None:raise RuntimeError('Cannot attribute reply: '+str(path))
        arm,task=request['path'].strip('/').split('/')[:2]
        history=groups.setdefault((arm,task),{})
        for call_id in ids:history[call_id]=remembered
        responses+=1
    result=[dict(arm=arm,task=task,replies=replies) for (arm,task),replies in groups.items()]
    path=D/'assistant_history_snapshot.json';temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,ensure_ascii=False)+'\n');temporary.replace(path)
    print(json.dumps(dict(responses=responses,conversations=len(groups),cached_tool_call_ids=sum(len(g) for g in groups.values()),bytes=path.stat().st_size)),flush=True)


if __name__=='__main__':snapshot()
