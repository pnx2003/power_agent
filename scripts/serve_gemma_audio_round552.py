"""Isolated Gemma E2B audio specialist, using native HF template/response parser.

All source audio is retained. Clips longer than29s become consecutive segments
in the same model request, with time labels; there is no transcript substitution.
"""
import base64,io,json,math,os,sys,time,uuid,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
RUN=Path(os.environ.get('GEMMA_RUN_DIR',str(ROOT/'artifacts/qwen35_paper_completion_round552_20261108/gemma')))
MODEL_PATH='/cpfs01/models/google/gemma-4-E2B-it'
MODEL='gemma-4-e2b-it-audio'


def prepare_messages(messages,rate=16000):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    normalized=[];audios=[];proof=[]
    for message in messages:
        item=dict(message);content=message.get('content')
        if not isinstance(content,list):normalized.append(item);continue
        pieces=[]
        for part in content:
            if part.get('type')=='input_audio':
                payload=part['input_audio'];wave,sr=sf.read(io.BytesIO(base64.b64decode(payload['data'])),dtype='float32',always_2d=True)
                mono=wave.mean(axis=1)
                if sr!=rate:
                    divisor=math.gcd(sr,rate);mono=resample_poly(mono,rate//divisor,sr//divisor).astype(np.float32)
                sizes=[]
                for start in range(0,len(mono),29*rate):
                    chunk=mono[start:start+29*rate];audios.append(chunk);sizes.append(len(chunk))
                    pieces.extend([dict(type='text',text=f'[Consecutive audio segment {start/rate:.3f}–{(start+len(chunk))/rate:.3f} seconds]'),dict(type='audio')])
                proof.append(dict(source_frames=len(wave),source_rate=sr,resampled_frames=len(mono),segment_frames=sizes,complete=sum(sizes)==len(mono)))
            elif part.get('type')=='text':pieces.append(part)
            else:raise ValueError('This experimental specialist declares only text+audio modalities')
        item['content']=pieces;normalized.append(item)
    return normalized,audios,proof


def main():
    import torch
    from transformers import AutoProcessor,Gemma4ForConditionalGeneration
    from fastapi import FastAPI,HTTPException
    import uvicorn,threading
    RUN.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    # This image cannot initialize cuDNN; use the same BF16 convolution
    # through PyTorch CUDA kernels. Attention stays on SDPA.
    torch.backends.cudnn.enabled=False
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GEMMA_MEMORY_FRACTION','.35')),0)
    processor=AutoProcessor.from_pretrained(MODEL_PATH,local_files_only=True)
    model=Gemma4ForConditionalGeneration.from_pretrained(MODEL_PATH,local_files_only=True,
        dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    app=FastAPI();lock=threading.Lock()
    (RUN/'model_ready.json').write_text(json.dumps(dict(at=time.time(),model=MODEL,path=MODEL_PATH,torch=torch.__version__,cudnn_enabled=torch.backends.cudnn.enabled,cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'))))

    @app.get('/health')
    def health():return dict(status='ok',model=MODEL,modalities=['text','audio'])

    @app.get('/v1/models')
    def models():return dict(object='list',data=[dict(id=MODEL,object='model')])

    @app.post('/v1/chat/completions')
    def generate(body:dict):
        with lock:
            started=time.time();request_id=uuid.uuid4().hex
            try:
                torch.cuda.reset_peak_memory_stats()
                torch.backends.cudnn.enabled=False
                torch.backends.cuda.enable_cudnn_sdp(False)
                messages,audios,audio_proof=prepare_messages(body['messages'])
                text=processor.apply_chat_template(messages,tools=body.get('tools'),tokenize=False,
                    add_generation_prompt=True,enable_thinking=False)
                inputs=processor(text=text,audio=audios or None,sampling_rate=16000,return_tensors='pt').to(model.device)
                inputs={k:v.to(torch.bfloat16) if v.is_floating_point() else v for k,v in inputs.items()}
                prompt_tokens=inputs['input_ids'].shape[-1]
                limit=int(body.get('max_completion_tokens',body.get('max_tokens',24000)))
                if prompt_tokens+limit>131072:raise ValueError('Requested context exceeds native131072 tokens')
                temp=float(body.get('temperature',.6))
                options=dict(max_new_tokens=limit,do_sample=temp>0)
                if temp>0:options.update(temperature=temp,top_p=float(body.get('top_p',.95)))
                with torch.inference_mode():output=model.generate(**inputs,**options)
                raw=processor.decode(output[0,prompt_tokens:],skip_special_tokens=False)
                message=processor.parse_response(raw)
                message.setdefault('role','assistant');message.setdefault('content','')
                for call in message.get('tool_calls') or []:
                    call.setdefault('id','call_'+uuid.uuid4().hex[:16]);call.setdefault('type','function')
                    arguments=call['function']['arguments']
                    if not isinstance(arguments,str):call['function']['arguments']=json.dumps(arguments,ensure_ascii=False)
                generated=output.shape[-1]-prompt_tokens
                audit=dict(at=time.time(),id=request_id,model=MODEL,prompt_tokens=prompt_tokens,completion_tokens=generated,
                    elapsed=time.time()-started,audio=audio_proof,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,tool_calls=[c.get('function',{}).get('name') for c in message.get('tool_calls') or []])
                with (RUN/'requests.jsonl').open('a') as f:f.write(json.dumps(audit)+'\n')
                return dict(id='chatcmpl-'+request_id,object='chat.completion',created=int(time.time()),model=MODEL,
                    choices=[dict(index=0,message=message,finish_reason='tool_calls' if message.get('tool_calls') else ('length' if generated>=limit else 'stop'))],
                    usage=dict(prompt_tokens=prompt_tokens,completion_tokens=generated,total_tokens=prompt_tokens+generated))
            except Exception as error:
                with (RUN/'errors.jsonl').open('a') as f:f.write(json.dumps(dict(at=time.time(),type=type(error).__name__,error=str(error),traceback=traceback.format_exc()))+'\n')
                raise HTTPException(status_code=500,detail=str(error))
    uvicorn.run(app,host='0.0.0.0',port=18912,log_level='warning')
if __name__=='__main__':main()
