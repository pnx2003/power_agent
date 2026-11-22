"""Check whether retaining substantially more public context changes selection."""
import asyncio
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.validate_historical_trajectory_selection_round108 import POINT_SYSTEM,chat,public_record,save
BASE=ROOT/'artifacts/historical_selection_round108_20261015'
OUT=ROOT/'artifacts/full_context_selection_round113_20261015'


async def main():
    import httpx
    from tokenizers import Tokenizer
    from scripts.shared_endpoint_actor_reservations import acquire,release
    tokenizer=Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json')
    labels={r['candidate_id']:r for r in json.loads((BASE/'analysis_labels.json').read_text())['records']}
    public=json.loads((BASE/'public_index.json').read_text())['candidates']
    if not (OUT/'protocol.json').exists():
        for c in public:
            if not c['trace_truncated']:continue
            original=json.loads((BASE/'public_candidates'/(c['candidate_id']+'.json')).read_text())
            text,_=public_record(Path(labels[c['candidate_id']]['outcome']).parent,original['instruction'])
            ids=tokenizer.encode(text,add_special_tokens=False).ids
            retained=ids if len(ids)<=240000 else ids[:60000]+tokenizer.encode(
                '\n[PUBLIC TRAJECTORY MIDDLE OMITTED FOR CONTEXT]\n',add_special_tokens=False).ids+ids[-179970:]
            original.update(public_trace=tokenizer.decode(retained,skip_special_tokens=False),
                            original_trace_tokens=len(ids),retained_trace_tokens=len(retained),trace_truncated=len(ids)>240000)
            save(OUT/'public_candidates'/(c['candidate_id']+'.json'),original)
        save(OUT/'protocol.json',dict(registered_at=datetime.now(timezone.utc).isoformat(),
            expected_new_scores=sum(c['trace_truncated'] for c in public),trace_token_limit=240000,
            native_new_tokens=0,concurrency=1,inter_request_decode_window_sec=5,
            unchanged_scores_reused=sum(not c['trace_truncated'] for c in public),
            changed_variable='Only previously truncated public context: 72000 -> 240000 tokens.',
            classifier_system=POINT_SYSTEM,hidden_grades_used_for_inference=False))
    state_path=OUT/'runner.json'
    state=dict(pid=os.getpid(),phase='running',completed=0,started_at=datetime.now(timezone.utc).isoformat())
    save(state_path,state)
    yes=tokenizer.encode('YES',add_special_tokens=False).ids;no=tokenizer.encode('NO',add_special_tokens=False).ids
    async with httpx.AsyncClient(timeout=14400.,trust_env=False) as client:
        for file in sorted((OUT/'public_candidates').glob('*.json')):
            score_path=OUT/'scores'/file.name
            if score_path.exists() and json.loads(score_path.read_text()).get('phase')=='complete':continue
            # Inference reads the public record, not the outcome mapping above.
            c=json.loads(file.read_text())
            user='ORIGINAL TASK:\n'+c['instruction']+'\nPUBLIC EXECUTION RECORD:\n'+c['public_trace']+'\nAnswer YES or NO only.'
            ids=tokenizer.encode(chat(POINT_SYSTEM,user,False),add_special_tokens=False).ids
            assert len(ids)+1<262144
            claim=None
            while claim is None:
                claim=acquire('http://127.0.0.1:18610/v1',1,'r113-'+file.stem,'full-context-value-validation')
                if claim is None:await asyncio.sleep(3)
            r=dict(phase='submitted',input_tokens=len(ids)+1,trace_truncated=c['trace_truncated'])
            save(score_path,r)
            try:
                response=await client.post('http://127.0.0.1:18610/generate',json=dict(input_ids=ids+yes,
                    sampling_params=dict(max_new_tokens=0,temperature=1.),return_logprob=True,
                    token_ids_logprob=yes+no,return_text_in_logprobs=False,logprob_start_len=len(ids)-1))
                response.raise_for_status();d=response.json();meta=d['meta_info']
                lp={int(v[1]):float(v[0]) for v in meta['input_token_ids_logprobs'][-1]};m=max(lp[yes[0]],lp[no[0]])
                r.update(phase='complete',score=math.exp(lp[yes[0]]-m)/(math.exp(lp[yes[0]]-m)+math.exp(lp[no[0]]-m)),
                         prompt_tokens=meta['prompt_tokens'],completion_tokens=meta['completion_tokens'])
                save(score_path,r);state['completed']+=1;save(state_path,state)
                print(json.dumps(dict(candidate=file.stem,done=state['completed'],input=meta['prompt_tokens'])),flush=True)
            except Exception as error:
                r.update(phase='error',error=type(error).__name__+': '+str(error)[-500:]);save(score_path,r)
                raise
            finally:release(claim['token'],'full_context_score_finished')
            await asyncio.sleep(5)
    state.update(phase='terminal',finished_at=datetime.now(timezone.utc).isoformat());save(state_path,state)


if __name__=='__main__':asyncio.run(main())
