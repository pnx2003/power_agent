"""Paired local ClawArena evaluation with four scenarios and four RPC slots per arm."""
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
import httpx
import yaml
from clawarena_team.scoring.report import collect_scenario_metadata, build_run_report

ROOT=Path('/cpfs01/pnx/power_agent')
DEST=ROOT/'artifacts/clawarena_team_paired_round307_20261019'
OLD=ROOT/'artifacts/clawarena_team_local_round306_20261019'
PYTHON=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
DATA=ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team'
ARMS=('base','thought05')

def now():return datetime.now(timezone.utc).isoformat()
def write(name,value):
    path=DEST/name;path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def analyze(children):
    records={};summaries={}
    for arm in ARMS:
        rows,info=collect_scenario_metadata([DEST/arm/'runs'])
        records[arm]={r['scenario_id']:r for r in rows}
        report,md=build_run_report('clawarena-paired307-'+arm,rows)
        write(arm+'/report.json',report);(DEST/arm/'report.md').write_text(md)
        summaries[arm]=dict(completed_scenarios=len(rows),evaluated_rounds=sum(len(r.get('rounds',[])) for r in rows),
           passed_rounds=sum(bool(x.get('passed')) for r in rows for x in r.get('rounds',[])),
           child_pid=children[arm].pid if arm in children else None,
           exit_code=children[arm].poll() if arm in children else None)
    common=sorted(set(records['base'])&set(records['thought05']))
    counts={arm:0 for arm in ARMS};rounds=0;wins=losses=0
    for sid in common:
        a={r['id']:r for r in records['base'][sid]['rounds']};b={r['id']:r for r in records['thought05'][sid]['rounds']}
        for qid in sorted(set(a)&set(b)):
            av,bv=bool(a[qid]['passed']),bool(b[qid]['passed']);rounds+=1
            counts['base']+=av;counts['thought05']+=bv;wins+=bv>av;losses+=bv<av
    calls=[];journal=DEST/'physical_calls.jsonl'
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:calls.append(json.loads(line))
            except json.JSONDecodeError:continue
    costs={}
    for arm in ARMS:
        allcalls=[c for c in calls if c['arm']==arm]
        paired=[c for c in allcalls if c.get('scenario') in common]
        def usage(rows):return dict(requests=len(rows),input_tokens=sum((c.get('usage') or {}).get('prompt_tokens',0) for c in rows),
            output_tokens=sum((c.get('usage') or {}).get('completion_tokens',0) for c in rows),
            failed_requests=sum(c.get('status')!=200 for c in rows),unattributed_requests=sum(not c.get('scenario') for c in rows))
        costs[arm]=dict(all_attempts=usage(allcalls),paired_completed_scenarios=usage(paired))
    write('progress.json',dict(at=now(),controller_pid=os.getpid(),arms=summaries,
        paired=dict(scenarios=len(common),rounds=rounds,passed=counts,wins=wins,losses=losses),
        physical_costs=costs,unknown_not_counted_as_zero=True,comparison_scope='19 non-audio scenarios; not full41 reference pool'))

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    inventory=json.loads((OLD/'inventory.json').read_text());write('inventory.json',inventory)
    eligible=[r['scenario_id'] for r in inventory if r['status']=='queued']
    write('scope.json',dict(created_at=now(),model='Qwen/Qwen3.5-35B-A3B',local_only=True,
        scenarios=len(eligible),rounds=sum(r['rounds'] for r in inventory if r['status']=='queued'),
        concurrency_per_arm=4,physical_requests_per_arm=4,combined_physical_request_cap=8,
        base=dict(temperature=.6,top_p=.95,top_k=20,presence_penalty=0),
        thought05=dict(policy='hybrid_thought05',source='power_agent/hybrid_length_feedback_round295.py',
            boundary=8192,recovery_presence=.5,recovery_window=1,manager_only=True,
            signal='Original ERROR_LINE regex, new public tool results since preceding manager assistant reply; no verifier/hidden outcomes'),
        worker_pool='Identical Qwen llm/vlm fixedT0.6/p.95/k20/presence0; omni unavailable',
        transport='Both managers use identical local /generate with actual model tokenizer and SGLang original reasoning/tool parsers',
        main_reply_cap=24000,context_limits=dict(main=200000,subagent=100000),
        official_agent_loop_data_and_verifiers_unchanged=True,
        old_single_arm_run='Archived separately; repeated with matched transport and concurrency, not pooled into paired scores',
        limitations='21 audio scenarios blocked; one scenario missing official update files. Not official Gemma reference pool.'))
    env=dict(os.environ)
    for key in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'):env.pop(key,None)
    env['NO_PROXY']='127.0.0.1,localhost';env['CATEAM_PROVIDER_TIMEOUT_SEC']='1200'
    gateway=subprocess.Popen([str(PYTHON),str(ROOT/'scripts/clawarena_paired_proxy_round307.py')],cwd=ROOT,
         env=env,stdout=(DEST/'gateway.log').open('a'),stderr=subprocess.STDOUT)
    children={}
    try:
        for _ in range(120):
            if gateway.poll() is not None:raise RuntimeError('Gateway failed; see gateway.log')
            try:
                if httpx.get('http://127.0.0.1:18722/health',timeout=2,trust_env=False).status_code==200:break
            except httpx.TransportError:time.sleep(.5)
        else:raise RuntimeError('Gateway startup timed out')
        for arm in ARMS:
            folder=DEST/arm;folder.mkdir(exist_ok=True)
            cfg=yaml.safe_load((OLD/'config.yaml').read_text());cfg['paths']['concurrency']=4
            cfg['probe']['enabled']=True
            for key in ('llm','vlm'):cfg['model_pool'][key]['api_base']=f'http://127.0.0.1:18722/{arm}/pool/v1'
            (folder/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
            model=json.loads((OLD/'main_model.json').read_text());model['main']['api_base']=f'http://127.0.0.1:18722/{arm}/main/v1'
            write(arm+'/main_model.json',model)
            command=[str(PYTHON.parent/'clawarena-team'),'run','-d',str(DATA),'-t',','.join(eligible),
                     '--config',str(folder/'config.yaml'),'-m',json.dumps(model),'-c','4','-o',str(folder/'runs')]
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=(folder/'run.log').open('a'),stderr=subprocess.STDOUT)
            children[arm]=child;write(arm+'/launch.json',dict(started_at=now(),pid=child.pid,command=command))
        write('launch.json',dict(controller_pid=os.getpid(),gateway_pid=gateway.pid,children={a:p.pid for a,p in children.items()}))
        while any(p.poll() is None for p in children.values()):
            if gateway.poll() is not None:raise RuntimeError('Gateway exited during evaluation')
            analyze(children);time.sleep(30)
        analyze(children);write('terminal.json',dict(finished_at=now(),exit_codes={a:p.returncode for a,p in children.items()}))
    finally:
        for child in children.values():
            if child.poll() is None:child.terminate()
        gateway.terminate();gateway.wait(timeout=15)

if __name__=='__main__':main()
