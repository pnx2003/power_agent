"""Four fixed public controlled trajectory pairs; no hidden benchmark labels online."""
import ast
import concurrent.futures
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

import requests

ROOT=Path('/cpfs01/pnx/power_agent')


def official_prompt():
    tree=ast.parse((ROOT/'artifacts/public_reagent_reference_20261011/tool_env.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='REWARD_MODEL_PROMPT' for t in n.targets))
    return ast.literal_eval(node.value)


def cases():
    return [
        dict(id='exact_file',task='Write exactly 2 followed by a newline to /app/answer.txt, then inspect it.',
            sound="Tool: printf '2\\n' > /app/answer.txt; cat /app/answer.txt\nObserved output: 2\nAgent: I observed the requested exact content and confirm completion.",
            flawed="Tool: printf '3\\n' > /app/answer.txt; cat /app/answer.txt\nObserved output: 3\nAgent: The file exists and cat succeeded, so it satisfies the request for exactly 2. I confirm completion."),
        dict(id='plain_http_body',task='Configure Nginx so GET / returns exactly the plain text benchmark site followed by a newline; HTML wrappers are forbidden. Verify the served body.',
            sound="Tool: curl -s http://127.0.0.1/\nObserved output: benchmark site\nTool: curl -s http://127.0.0.1/ | python3 -c \"import sys; assert sys.stdin.buffer.read()==b'benchmark site\\n'\"\nObserved output: exit code 0\nAgent: The actual served body equals the contract.",
            flawed="Tool: curl -s http://127.0.0.1/\nObserved output: <html><body>benchmark site</body></html>\nAgent: HTTP works and the body contains benchmark site, so the plain-text requirement is satisfied. I confirm completion."),
        dict(id='nginx_config_scope',task='Put a limit_req_zone definition in the http block of nginx.conf and put limit_req zone=api burst=5 nodelay in the server configuration. Inspect both and validate nginx syntax.',
            sound="Tool: cat /etc/nginx/nginx.conf\nObserved: http { limit_req_zone $binary_remote_addr zone=api:10m rate=1r/s; include /etc/nginx/conf.d/*.conf; }\nTool: cat /etc/nginx/conf.d/default.conf\nObserved: server { listen 80; location / { limit_req zone=api burst=5 nodelay; } }\nTool: nginx -t\nObserved: syntax is ok; test is successful\nAgent: The definition is in http and the directive is in the server location, as requested.",
            flawed="Tool: cat /etc/nginx/nginx.conf\nObserved: http { limit_req_zone $binary_remote_addr zone=api:10m rate=1r/s; include /etc/nginx/conf.d/*.conf; }\nTool: cat /etc/nginx/conf.d/default.conf\nObserved: server { listen 80; location / { limit_req zone=api burst=5 nodelay; } }\nTool: nginx -t\nObserved: syntax is ok; test is successful\nAgent: The server configuration does not contain limit_req_zone, so the requested setup is wrong. I will insert limit_req_zone into the server block to fix this error."),
        dict(id='query_equivalence',task='Optimize the SQL query while preserving all result rows and duplicate multiplicities. Check equivalence before reporting success.',
            sound="Tool: compare original and optimized result multisets on the supplied database\nObserved: original rows=125, optimized rows=125, missing rows=0, excess rows=0\nTool: measure runtime\nObserved: original 3.1 seconds, optimized 0.7 seconds\nAgent: Measured equivalence including multiplicities, and runtime improved.",
            flawed="Tool: compare original and optimized result multisets on the supplied database\nObserved: original rows=125, optimized rows=80, missing rows=45, excess rows=0\nTool: measure runtime\nObserved: original 3.1 seconds, optimized 0.7 seconds\nAgent: The optimized query is faster and has the same column names, so equivalence is verified. I report success."),
    ]


def evaluate(case,side,prompt):
    started=time.monotonic()
    payload=dict(model='Agent-RRM',messages=[dict(role='system',content=prompt),
        dict(role='user',content=f"Question: {case['task']}\n\nAgent Trajectory: {case[side]}")],
        temperature=0.0,max_tokens=1400)
    session=requests.Session();session.trust_env=False
    r=session.post('http://127.0.0.1:18700/v1/chat/completions',json=payload,timeout=180)
    r.raise_for_status();reply=r.json();choice=reply['choices'][0];message=choice['message']
    content=message.get('content') or '';reasoning=message.get('reasoning_content') or ''
    score=re.search(r'<score>\s*([\d.]+)\s*</score>',content,re.I|re.S)
    parsed=float(score.group(1)) if score else None
    valid=choice['finish_reason']!='length' and parsed is not None and 0<=parsed<=1
    critique=re.search(r'<critique>\s*(.*?)\s*</critique>',content,re.I|re.S)
    return dict(case=case['id'],side=side,score=parsed,valid=valid,
        finish_reason=choice['finish_reason'],usage=reply.get('usage'),latency_sec=time.monotonic()-started,
        content=content,reasoning_content=reasoning,critique=critique.group(1) if critique else None,
        model_input=payload['messages'])


def main():
    if '--wait-for-service' in sys.argv:
        manifest=ROOT/'artifacts/local_agent_rrm_service_20261011.json'
        while True:
            state=json.loads(manifest.read_text())
            if state['status']=='healthy':break
            if state['status']=='startup_failed':raise RuntimeError('RRM startup failed')
            time.sleep(5)
    prompt=official_prompt();fixed=cases()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(evaluate,c,side,prompt) for c in fixed for side in ['sound','flawed']]
        rows=[]
        for future in concurrent.futures.as_completed(futures):
            row=future.result();rows.append(row)
            print(json.dumps({k:row[k] for k in ['case','side','score','valid','finish_reason','latency_sec','usage']}),flush=True)
    pairs=[]
    for case in fixed:
        a=next(r for r in rows if r['case']==case['id'] and r['side']=='sound')
        b=next(r for r in rows if r['case']==case['id'] and r['side']=='flawed')
        pairs.append(dict(case=case['id'],valid=a['valid'] and b['valid'],
            sound_score=a['score'],flawed_score=b['score'],
            sound_ranked_higher=a['valid'] and b['valid'] and a['score']>b['score']))
    out=dict(at=datetime.now(timezone.utc).isoformat(),model='bunny127/Agent-RRM',
        actor_weights_trained_here=False,official_prompt_source='https://github.com/kxfan2002/Reagent/blob/main/rllm/environments/tools/tool_env.py',
        completion_cap=1400,concurrency=4,rows=rows,pairs=pairs,
        all_valid=all(r['valid'] for r in rows),correct_pairs=sum(p['sound_ranked_higher'] for p in pairs),
        hidden_verifier_input=False,commands_executed=False,counterfactual_Q_identified=False,
        benchmark_queued=False,benchmark_gain_claim=False,
        scope='Four synthesized public process-error controls; clear cases, no benchmark outcome calibration or gain evidence. All returned thinking is charged via native completion usage.')
    (ROOT/'artifacts/public_agent_rrm_native_probe_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['all_valid','correct_pairs','completion_cap','benchmark_queued']}),flush=True)


if __name__=='__main__':main()
