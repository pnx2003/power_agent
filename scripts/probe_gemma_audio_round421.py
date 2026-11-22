"""Live speech + native Read tool-call checks before the official scenario."""
import base64,json,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/gemma_audio_round421_20261030'
MODEL='gemma-4-e2b-it-audio'
OP=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def post(payload):
    request=urllib.request.Request('http://127.0.0.1:18902/v1/chat/completions',data=json.dumps(dict(model=MODEL,temperature=.6,**payload)).encode(),headers={'Content-Type':'application/json'})
    try:
        with OP.open(request,timeout=300) as r:return json.load(r)
    except urllib.error.HTTPError as e:
        return dict(error=e.read().decode(),status=e.code)


def main():
    for _ in range(120):
        try:
            with OP.open('http://127.0.0.1:18902/health',timeout=2) as r:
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
    speech_ok=bool(speech.get('choices') and speech['choices'][0]['message'].get('content'))
    calls=tool.get('choices',[dict(message={})])[0]['message'].get('tool_calls') or []
    tool_ok=bool(calls and calls[0]['function']['name']=='Read')
    (RUN/'probe_result.json').write_text(json.dumps(dict(at=time.time(),speech_passed=speech_ok,native_tool_call_passed=tool_ok,passed=speech_ok and tool_ok,audio_file=str(file)),indent=2))
    print(json.dumps(dict(speech_passed=speech_ok,native_tool_call_passed=tool_ok)))
if __name__=='__main__':main()
