"""Stateless Responses-to-chat transport for a self-hosted Qwen endpoint."""
import copy
import json
import time
import uuid

def chat_request(body,assistant_history=None):
    messages=[]
    if body.get('instructions'):messages.append(dict(role='system',content=body['instructions']))
    items=body.get('input',[])
    if isinstance(items,str):items=[dict(role='user',content=items)]
    thinking=None
    for item in items:
        kind=item.get('type','message')
        if kind=='reasoning':
            thinking=''.join(p.get('text','') for p in item.get('summary',[]));continue
        if kind=='function_call':
            call=dict(id=item['call_id'],type='function',function=dict(name=item['name'],arguments=item['arguments']))
            if messages and messages[-1]['role']=='assistant':messages[-1].setdefault('tool_calls',[]).append(call)
            else:messages.append(dict(role='assistant',content='',tool_calls=[call]))
            if thinking:messages[-1]['reasoning_content']=thinking;thinking=None
            continue
        if kind=='function_call_output':
            output=item.get('output','')
            images=[]
            if isinstance(output,list):
                images=[dict(type='image_url',image_url=dict(url=p['image_url'])) for p in output if p.get('type')=='input_image']
                output='\n'.join(p.get('text','') for p in output if p.get('type') in ('input_text','output_text','text'))
            elif not isinstance(output,str):output=json.dumps(output,ensure_ascii=False)
            msg=dict(role='tool',tool_call_id=item['call_id'],content=output)
            if item.get('is_error') is True:msg['is_error']=True
            messages.append(msg)
            if images:messages.append(dict(role='user',content=images))
            continue
        if kind!='message':raise ValueError('Unsupported Responses item type: '+kind)
        role=item.get('role','user');role='system' if role=='developer' else role
        content=item.get('content','')
        if isinstance(content,list):
            converted=[]
            for part in content:
                if part['type'] in ('input_text','output_text','text'):converted.append(dict(type='text',text=part['text']))
                elif part['type']=='input_image':converted.append(dict(type='image_url',image_url=dict(url=part['image_url'])))
                else:raise ValueError('Unsupported Responses content type: '+part['type'])
            content='\n'.join(p['text'] for p in converted) if all(p['type']=='text' for p in converted) else converted
        msg=dict(role=role,content=content)
        if role=='assistant' and thinking:msg['reasoning_content']=thinking;thinking=None
        # LiteLLM can serialize a single Anthropic assistant turn as function
        # calls followed by a message. Keep that turn together before its tool
        # results; separate assistant messages change Qwen's chat history.
        if role=='assistant' and messages and messages[-1]['role']=='assistant':
            previous=messages[-1]
            if isinstance(previous.get('content'),str) and isinstance(content,str):
                previous['content']='\n'.join(s for s in (previous['content'],content) if s)
            else:
                parts=previous.get('content') or []
                if isinstance(parts,str):parts=[dict(type='text',text=parts)]
                previous['content']=parts+(content if isinstance(content,list) else [dict(type='text',text=content)])
            if msg.get('reasoning_content'):previous['reasoning_content']=msg['reasoning_content']
        else:messages.append(msg)
    # Anthropic -> LiteLLM Responses history flattens thinking blocks into
    # output_text. Recover the exact assistant reply we previously returned,
    # using its stable tool-call ID rather than guessing which text is thought.
    if assistant_history:
        for message in messages:
            known=next((assistant_history[c['id']] for c in message.get('tool_calls',[])
                        if c['id'] in assistant_history),None)
            if known is not None:
                message['content']=known.get('content') or ''
                if known.get('reasoning_content'):
                    message['reasoning_content']=known['reasoning_content']
    tools=[]
    for tool in body.get('tools',[]):
        if tool.get('type')!='function':raise ValueError('Only model-native function tools are supported')
        tools.append(dict(type='function',function={k:v for k,v in tool.items() if k!='type'}))
    return dict(model=body.get('model'),messages=messages,tools=tools,
                max_completion_tokens=body.get('max_output_tokens') or 65536,stream=False)

def response_object(chat,request):
    choice=chat['choices'][0];msg=choice['message'];output=[]
    if msg.get('reasoning_content'):
        output.append(dict(id='rs_'+uuid.uuid4().hex,type='reasoning',summary=[dict(type='summary_text',text=msg['reasoning_content'])]))
    if msg.get('content'):
        output.append(dict(id='msg_'+uuid.uuid4().hex,type='message',status='completed',role='assistant',
             content=[dict(type='output_text',text=msg['content'],annotations=[])]))
    for call in msg.get('tool_calls') or []:
        output.append(dict(id='fc_'+uuid.uuid4().hex,type='function_call',status='completed',call_id=call['id'],
                           name=call['function']['name'],arguments=call['function']['arguments']))
    usage=chat['usage'];incomplete=choice['finish_reason']=='length'
    return dict(id='resp_'+uuid.uuid4().hex,object='response',created_at=int(time.time()),status='incomplete' if incomplete else 'completed',
        model=chat['model'],output=output,error=None,incomplete_details=dict(reason='max_output_tokens') if incomplete else None,
        instructions=request.get('instructions'),max_output_tokens=request.get('max_output_tokens'),parallel_tool_calls=True,
        tool_choice=request.get('tool_choice','auto'),tools=request.get('tools',[]),
        usage=dict(input_tokens=usage['prompt_tokens'],output_tokens=usage['completion_tokens'],total_tokens=usage['total_tokens'],
                   input_tokens_details=dict(cached_tokens=usage.get('prompt_tokens_details',{}).get('cached_tokens',0)),
                   output_tokens_details=dict(reasoning_tokens=usage.get('completion_tokens_details',{}).get('reasoning_tokens',0))))

async def stream(response):
    sequence=0
    def event(kind,**data):
        nonlocal sequence
        item=dict(type=kind,sequence_number=sequence,**data);sequence+=1
        return 'event: '+kind+'\ndata: '+json.dumps(item,ensure_ascii=False)+'\n\n'
    initial=copy.deepcopy(response);initial.update(status='in_progress',output=[],usage=None)
    yield event('response.created',response=initial)
    yield event('response.in_progress',response=initial)
    for index,item in enumerate(response['output']):
        partial=copy.deepcopy(item)
        if item['type']=='function_call':partial.update(status='in_progress',arguments='')
        elif item['type']=='message':partial.update(status='in_progress',content=[])
        else:partial['summary']=[]
        yield event('response.output_item.added',output_index=index,item=partial)
        base=dict(item_id=item['id'],output_index=index)
        if item['type']=='reasoning':
            for summary_index,part in enumerate(item['summary']):
                yield event('response.reasoning_summary_part.added',**base,summary_index=summary_index,part=dict(type='summary_text',text=''))
                yield event('response.reasoning_summary_text.delta',**base,summary_index=summary_index,delta=part['text'])
                yield event('response.reasoning_summary_text.done',**base,summary_index=summary_index,text=part['text'])
                yield event('response.reasoning_summary_part.done',**base,summary_index=summary_index,part=part)
        elif item['type']=='message':
            for content_index,part in enumerate(item['content']):
                yield event('response.content_part.added',**base,content_index=content_index,part=dict(type='output_text',text='',annotations=[]))
                yield event('response.output_text.delta',**base,content_index=content_index,delta=part['text'])
                yield event('response.output_text.done',**base,content_index=content_index,text=part['text'])
                yield event('response.content_part.done',**base,content_index=content_index,part=part)
        elif item['type']=='function_call':
            yield event('response.function_call_arguments.delta',**base,delta=item['arguments'])
            yield event('response.function_call_arguments.done',**base,arguments=item['arguments'],name=item['name'])
        yield event('response.output_item.done',output_index=index,item=item)
    yield event('response.incomplete' if response['status']=='incomplete' else 'response.completed',response=response)
