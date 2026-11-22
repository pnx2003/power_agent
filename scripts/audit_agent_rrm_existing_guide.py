"""Score the unfiltered existing twenty guide trajectories; attach labels offline."""
import concurrent.futures
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import time

import requests
from tokenizers import Tokenizer
from scripts.probe_public_agent_rrm import ROOT,official_prompt


def public_input(cell,tokenizer):
    paths=list(Path(cell['job']).glob('*/agent/trajectory.json'))
    assert len(paths)==1
    data=json.loads(paths[0].read_text());steps=data['steps'];question=steps[0]['message']
    public=[]
    for step in steps[1:]:
        public.append(json.dumps({k:step[k] for k in ['source','message','reasoning_content','tool_calls','observation'] if k in step},ensure_ascii=False))
    allowance=24500-len(tokenizer.encode(question,add_special_tokens=False).ids)
    selected=[];tokens=0
    for row in reversed(public):
        n=len(tokenizer.encode(row,add_special_tokens=False).ids)
        if tokens+n>allowance:break
        selected.append(row);tokens+=n
    assert selected,'Final public turn alone exceeds the input limit'
    selected.reverse();omitted=len(public)-len(selected)
    trajectory=('Earlier public turns omitted for context length; judge only the visible suffix.\n' if omitted else '')+'\n'.join(selected)
    return question,trajectory,dict(trajectory_path=str(paths[0]),public_turns=len(public),
        retained_public_turns=len(selected),omitted_public_turns=omitted,retained_trajectory_tokens=tokens)


def evaluate(cell,tokenizer,prompt):
    question,trajectory,context=public_input(cell,tokenizer)
    messages=[dict(role='system',content=prompt),dict(role='user',content=f'Question: {question}\n\nAgent Trajectory: {trajectory}')]
    session=requests.Session();session.trust_env=False;started=time.monotonic()
    response=session.post('http://127.0.0.1:18700/v1/chat/completions',
        json=dict(model='Agent-RRM',messages=messages,temperature=0.,max_tokens=1400),timeout=180)
    response.raise_for_status();reply=response.json();choice=reply['choices'][0];content=choice['message'].get('content') or ''
    score=re.search(r'<score>\s*([\d.]+)\s*</score>',content,re.I|re.S)
    value=float(score.group(1)) if score else None
    return dict(host=cell['host'],task=cell['task'],seed=cell['seed'],job=cell['job'],context=context,
        score=value,valid=choice['finish_reason']!='length' and value is not None and 0<=value<=1,
        finish_reason=choice['finish_reason'],usage=reply.get('usage'),latency_sec=time.monotonic()-started,
        response_text=content,public_model_messages=messages)


def main():
    manifest=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    jobs=[c['matched_guide_job'] for c in manifest['cells'] if c['arm']=='bounded_thought_guided_hard']
    assert len(jobs)==len(set(jobs))==20
    cells=[next(c for c in manifest['cells'] if c['job']==job and c['arm']=='guide') for job in jobs]
    assert all(c.get('result') and not c['result']['exception'] for c in cells)
    tokenizer=Tokenizer.from_file('/cpfs01/models/bunny127/Agent-RRM/tokenizer.json');prompt=official_prompt()
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(evaluate,c,tokenizer,prompt) for c in cells]
        for future in concurrent.futures.as_completed(futures):
            row=future.result();rows.append(row)
            print(json.dumps({k:row[k] for k in ['host','task','seed','score','valid','finish_reason','latency_sec','usage']}),flush=True)
    # Hidden verifier results enter only the offline analysis, after critic calls.
    for row in rows:
        c=next(c for c in cells if c['job']==row['job']);row['offline_verified_reward']=c['result']['reward']
    good=[r for r in rows if r['valid'] and r['offline_verified_reward']==1]
    bad=[r for r in rows if r['valid'] and r['offline_verified_reward']==0]
    auc=sum((a['score']>b['score'])+.5*(a['score']==b['score']) for a in good for b in bad)/(len(good)*len(bad)) if good and bad else None
    out=dict(at=datetime.now(timezone.utc).isoformat(),model='bunny127/Agent-RRM',rows=rows,
        scored=len(rows),valid=sum(r['valid'] for r in rows),successes=len(good),failures=len(bad),
        descriptive_outcome_AUC=auc,mean_success_score=sum(r['score'] for r in good)/len(good) if good else None,
        mean_failure_score=sum(r['score'] for r in bad)/len(bad) if bad else None,
        hidden_reward_used_as_model_input=False,selection='All twenty existing matched guide slots, without reward filtering.',
        threshold_fitted=False,counterfactual_Q_identified=False,benchmark_gain_claim=False,
        scope='Retrospective process/outcome association only. Public suffixes omit earlier turns when needed. Repeated task/seed/model slots are not independent tasks, and realized reward is not same-state continuation Q.')
    (ROOT/'artifacts/public_agent_rrm_existing_guide_audit_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
