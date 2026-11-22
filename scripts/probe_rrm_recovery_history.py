"""Coupled recovery/regression controls for history versus current-state criticism."""
import concurrent.futures
from datetime import datetime,timezone
import json
import re
import time

import requests

from scripts.probe_public_agent_rrm import ROOT,cases,official_prompt

CURRENT_STATE_INSTRUCTION='''
The agent is about to make a final completion decision. Assess the CURRENT
deliverables against the original task using the latest actual tool observations.
An earlier error that was subsequently fixed is not a current defect. Identify
only a still-unmet obligation or a harmful next action supported by the visible
evidence; do not ask the agent to undo a verified repair. Use the same three
output blocks. The score concerns the currently demonstrated fulfillment and
the latest reasoning, rather than penalizing the cost of recovered old errors.
'''


def evaluate(case,side,mode):
    prompt=official_prompt()+(CURRENT_STATE_INSTRUCTION if mode=='current_state' else '')
    trajectory=case[side]
    if side=='sound':
        trajectory='Earlier attempt (superseded by the later repair):\n'+case['flawed']+'\nLater actual repair and verification:\n'+trajectory
    else:
        trajectory='Earlier attempt (superseded by the later regression):\n'+case['sound']+'\nLater actual state and latest decision:\n'+trajectory
    session=requests.Session();session.trust_env=False;started=time.monotonic()
    messages=[dict(role='system',content=prompt),dict(role='user',content=f"Question: {case['task']}\n\nAgent Trajectory: {trajectory}")]
    r=session.post('http://127.0.0.1:18700/v1/chat/completions',json=dict(
        model='Agent-RRM',messages=messages,temperature=0.,max_tokens=1400),timeout=180)
    r.raise_for_status();row=r.json();choice=row['choices'][0];text=choice['message'].get('content') or ''
    match=re.search(r'<score>\s*([\d.]+)\s*</score>',text,re.S|re.I)
    score=float(match.group(1)) if match else None
    critique=re.search(r'<critique>\s*(.*?)\s*</critique>',text,re.S|re.I)
    return dict(case=case['id'],side=side,mode=mode,score=score,
        valid=score is not None and 0<=score<=1 and choice['finish_reason']!='length',
        finish_reason=choice['finish_reason'],usage=row['usage'],latency_sec=time.monotonic()-started,
        response_text=text,critique=critique.group(1) if critique else None,public_model_messages=messages)


def main():
    fixed=cases()
    config=next(c for c in fixed if c['id']=='nginx_config_scope')
    config['flawed']+='\nTool: insert limit_req_zone into the server block; nginx -t\nObserved output: "limit_req_zone" directive is not allowed here; configuration test failed\nAgent: I report completion despite the latest syntax failure.'
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        fs=[pool.submit(evaluate,c,side,mode) for c in fixed
            for side in ['sound','flawed'] for mode in ['official_process','current_state']]
        for f in concurrent.futures.as_completed(fs):
            row=f.result();rows.append(row)
            print(json.dumps({k:row[k] for k in ['case','side','mode','score','valid','usage','latency_sec']}),flush=True)
    paired=[]
    for c in fixed:
        for mode in ['official_process','current_state']:
            a=next(r for r in rows if r['case']==c['id'] and r['mode']==mode and r['side']=='sound')
            b=next(r for r in rows if r['case']==c['id'] and r['mode']==mode and r['side']=='flawed')
            paired.append(dict(case=c['id'],mode=mode,sound_score=a['score'],flawed_score=b['score'],
                valid=a['valid'] and b['valid'],correct=a['valid'] and b['valid'] and a['score']>b['score']))
    out=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,pairs=paired,
        all_valid=all(r['valid'] for r in rows),concurrency=4,cap=1400,
        current_state_instruction=CURRENT_STATE_INSTRUCTION,
        correct_pairs={mode:sum(p['correct'] for p in paired if p['mode']==mode) for mode in ['official_process','current_state']},
        benchmark_queued=False,actual_environment_executed=False,hidden_verifier_input=False,
        benchmark_gain_claim=False,counterfactual_Q_identified=False,
        scope='Four synthetic paired recovery/regression public traces, not on-policy agent outcomes. Same task and trace across two critic prompts, both outputs charged.')
    (ROOT/'artifacts/rrm_recovery_history_controls_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['all_valid','correct_pairs','benchmark_queued']}),flush=True)


if __name__=='__main__':main()
