"""Benchmark-owned identity and actual tool schemas for paper adapters."""
import copy
import json


def conversation_key(job,body,audit):
    objective=next((m.get('content','') for m in body['messages'] if m.get('role')=='user'),'')
    if job['benchmark']=='skillsbench' and audit.get('scenario'):
        return (audit['scenario'],'skillsbench task')
    return (audit.get('scenario'),json.dumps(objective,ensure_ascii=False))


def action_schema(tools):
    alternatives=[]
    for tool in tools:
        f=tool['function']
        alternatives.append(dict(type='object',properties=dict(name=dict(type='string',enum=[f['name']]),
            arguments=copy.deepcopy(f.get('parameters',dict(type='object')))),required=['name','arguments']))
    item=dict(anyOf=alternatives) if alternatives else dict(type='object',properties=dict(
        name=dict(type='string'),arguments=dict(type='object')),required=['name','arguments'])
    return dict(type='object',properties=dict(content=dict(type='string'),tool_calls=dict(type='array',items=item)),required=['tool_calls'])


def multimodal_context(messages):
    """Keep image bytes in the model's image channel, outside text serialization."""
    messages=copy.deepcopy(messages);images=[]
    for message in messages:
        if not isinstance(message.get('content'),list):continue
        parts=[]
        for part in message['content']:
            if part.get('type') in ['image','image_url']:
                url=part.get('image') if part['type']=='image' else part['image_url']['url']
                images.append(url);parts.append(dict(type='text',text=f'[Public image {len(images)} attached]'))
            else:parts.append(part)
        message['content']=parts
    return messages,images
