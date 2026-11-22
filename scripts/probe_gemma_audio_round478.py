"""Live speech + native Read tool-call checks before the official scenario."""
import base64,json,time,urllib.request,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/qwen_gemma_rebalance_round478_20261101/gemma'
MODEL='gemma-4-e2b-it-audio'
ENDPOINT=os.environ['GEMMA_REMOTE_ENDPOINT']
OP=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def post(payload):
    request=urllib.request.Request(ENDPOINT+'/v1/chat/completions',data=json.dumps(dict(model=MODEL,temperature=.6,**payload)).encode(),headers={'Content-Type':'application/json'})
    try:
        with OP.open(request,timeout=300) as r:return json.load(r)
    except urllib.error.HTTPError as e:
        return dict(error=e.read().decode(),status=e.code)


def main():
    for _ in range(120):
        try:
            with OP.open(ENDPOINT+'/health',timeout=2) as r:
                if r.status==200:break
        except OSError:pass
        time.sleep(2)
    else:raise RuntimeError('Gemma audio service did not become ready')
    file=ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios/s_ab_test_postmortem/workspace/analytics/exec_voicemail.wav'
    audio=dict(type='input_audio',input_audio=dict(format='wav',data=base64.b64encode(file.read_bytes()).decode()))
    speech=post(dict(messages=[dict(role='user',content=[audio,dict(type='text',text='Transcribe the complete recording in English, retaining numbers and concrete requests. Include all consecutive segments.')])],max_completion_tokens=1024))
    (RUN/'speech_probe.json').write_text(json.dumps(speech,ensure_ascii=False,indent=2))
    tools=[dict(type='function',function=dict(name='Read',description='Read a file from the workspace.',parameters=dict(type='object',properties=dict(file_path=dict(type='string')),required=['file_path'])))]
    tool=post(dict(messages=[dict(role='user',content='Read /workspace/audio/recording.wav using the Read tool now.')],tools=tools,max_completion_tokens=512))
    (RUN/'tool_probe.json').write_text(json.dumps(tool,ensure_ascii=False,indent=2))
    import soundfile as sf
    files=list((ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios').rglob('*.wav'))
    longest=max(files,key=lambda p: sf.info(p).duration)
    long_part=dict(type='input_audio',input_audio=dict(format='wav',data=base64.b64encode(longest.read_bytes()).decode()))
    long_response=post(dict(messages=[dict(role='user',content=[long_part,dict(type='text',text='Summarize the complete recording, retaining important numbers and requests from every segment.')])],max_completion_tokens=1024))
    (RUN/'long_audio_probe.json').write_text(json.dumps(dict(file=str(longest),duration=sf.info(longest).duration,response=long_response),ensure_ascii=False,indent=2))
    long_ok=bool(long_response.get('choices') and long_response['choices'][0]['message'].get('content'))
    speech_ok=bool(speech.get('choices') and 'conversion' in speech['choices'][0]['message'].get('content','').lower())
    calls=tool.get('choices',[dict(message={})])[0]['message'].get('tool_calls') or []
    tool_ok=bool(calls and calls[0]['function']['name']=='Read')
    (RUN/'probe_result.json').write_text(json.dumps(dict(at=time.time(),speech_passed=speech_ok,native_tool_call_passed=tool_ok,passed=speech_ok and tool_ok and long_ok,long_audio_passed=long_ok,endpoint=ENDPOINT,audio_file=str(file)),indent=2))
    print(json.dumps(dict(speech_passed=speech_ok,native_tool_call_passed=tool_ok)))
if __name__=='__main__':main()
