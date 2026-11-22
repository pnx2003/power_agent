"""Fresh paired ClawArena run queued after SkillsBench, three servers at eight each."""
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
import time
from datetime import datetime,timezone
import httpx
import yaml
from clawarena_team.scoring.report import collect_scenario_metadata,build_run_report,paper_composite_from_legacy

ROOT=Path('/cpfs01/pnx/power_agent')
DEST=ROOT/'artifacts/clawarena_team_paired_round314_20261019'
PREVIOUS=ROOT/'artifacts/clawarena_team_paired_round307_20261019'
PYTHON=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
DATA=ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team'
ARMS=('base','thought05')

def now():return datetime.now(timezone.utc).isoformat()
def write(name,value):
    path=DEST/name;path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)

def read_calls(path):
    rows=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:continue
    return rows

def usage(calls):
    return dict(requests=len(calls),input_tokens=sum((c.get('usage') or {}).get('prompt_tokens',0) for c in calls),
         output_tokens=sum((c.get('usage') or {}).get('completion_tokens',0) for c in calls),
         failed_requests=sum(c.get('status')!=200 for c in calls))

def session_cost(sources,common):
    cost=dict(input_tokens=0,output_tokens=0,cache_tokens=0,responses=0);seen=set()
    for sid in common:
        for path in (Path(sources[sid]).parent/'sessions').rglob('*.jsonl'):
            for line in path.read_text().splitlines():
                row=json.loads(line)
                if row.get('role')!='assistant' or not row.get('provider_usage') or row['uuid'] in seen:continue
                seen.add(row['uuid']);u=row['provider_usage'];cost['responses']+=1
                cost['input_tokens']+=u.get('prompt_tokens',0);cost['output_tokens']+=u.get('completion_tokens',0)
                cost['cache_tokens']+=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0)
    return cost

def analyze(children):
    records={};infos={};summaries={}
    for arm in ARMS:
        roots=[DEST/arm/'runs']
        
        rows,info=collect_scenario_metadata(roots);records[arm]={r['scenario_id']:r for r in rows};infos[arm]=info
        report,md=build_run_report('clawarena-paired314-'+arm,rows)
        write(arm+'/report.json',report);(DEST/arm/'report.md').write_text(md)
        summaries[arm]=dict(completed_scenarios=len(rows),evaluated_rounds=sum(len(r['rounds']) for r in rows),
             passed_rounds=sum(bool(q['passed']) for r in rows for q in r['rounds']),
             child_pid=children[arm].pid if arm in children else None,exit_code=children[arm].poll() if arm in children else 0,
             paper_sms=paper_composite_from_legacy(report['composite'])['SMS'])
    common=sorted(set(records['base'])&set(records['thought05']));paired_reports={};counts={};costs={};wins=losses=0
    for arm in ARMS:
        r,_=build_run_report('paired314-'+arm,[records[arm][sid] for sid in common]);counts[arm]=r['rounds_pass']
        paired_reports[arm]=dict(passed=r['rounds_pass'],rounds=r['rounds_total'],paper_sms=paper_composite_from_legacy(r['composite'])['SMS'])
        costs[arm]=session_cost(infos[arm]['sources'],common)
    for sid in common:
        base={r['id']:r for r in records['base'][sid]['rounds']};method={r['id']:r for r in records['thought05'][sid]['rounds']}
        for qid in base.keys()&method.keys():
            wins+=method[qid]['passed']>base[qid]['passed'];losses+=method[qid]['passed']<base[qid]['passed']
    new_calls=read_calls(DEST/'physical_calls.jsonl')
    stages=read_calls(DEST/'sampling_stages.jsonl')
    write('progress.json',dict(at=now(),controller_pid=os.getpid(),arms=summaries,
        paired=dict(scenarios=len(common),rounds=paired_reports['base']['rounds'],passed=counts,wins=wins,losses=losses,
            metrics=paired_reports,provider_usage_costs=costs,
            cost_ratios={k:costs['thought05'][k]/costs['base'][k] if costs['base'][k] else None for k in ('input_tokens','output_tokens')}),
        all_attempt_costs=dict(base=usage([r for r in new_calls if r['arm']=='base']),
                              corrected_method=usage([r for r in new_calls if r['arm']=='thought05'])),
        recovery_replies=sum(bool(r.get('recovery')) for r in stages if r['arm']=='thought05'),
        metadata_sources={arm:infos[arm]['sources'] for arm in ARMS},
        unknown_not_counted_as_zero=True,comparison_scope='19 eligible non-audio scenarios,121 rounds; corrected manager only; fixedT0.6 base',
        cost_scope='Paired costs include all main/subagent provider usage in completed scenario logs, input includes cache. All totals use this fresh run only.'))

def preflight():
    messages=[{'role':'user','content':'Run a command.'},{'role':'assistant','content':'Previous attempt.'},
              {'role':'tool','tool_call_id':'test','content':'[subagent error] agent x exceeded token limit 100000 (cur=101760)'},
              {'role':'user','content':'Reply exactly OK.'}]
    payload=dict(model='Qwen/Qwen3.5-35B-A3B',messages=messages,max_completion_tokens=1200)
    response=httpx.post('http://127.0.0.1:18724/thought05/main/v1/chat/completions',json=payload,trust_env=False,timeout=180)
    response.raise_for_status()
    stages=read_calls(DEST/'sampling_stages.jsonl');last=stages[-1]
    assert last['recovery'] and last['stages'][0]['phase']=='recovery_thought',last
    assert last['stages'][0]['parameters']['presence_penalty']==.5,last
    assert last['natural_thought_close'] and last['stages'][-1]['phase']=='action',last
    folder=DEST/'preflight';folder.mkdir(exist_ok=True)
    for name in ('physical_calls.jsonl','sampling_stages.jsonl'):(DEST/name).replace(folder/name)
    write('preflight/result.json',dict(passed=True,at=now(),response=response.json(),verified_stages=last))

def main():
    if (DEST/'launch.json').exists():raise RuntimeError('Preserve existing experiment; do not relaunch into this destination')
    DEST.mkdir(parents=True,exist_ok=True)
    inventory=json.loads((PREVIOUS/'inventory.json').read_text());write('inventory.json',inventory)
    eligible=[r['scenario_id'] for r in inventory if r['status']=='queued']
    reused=set()
    pending=[sid for sid in eligible if sid not in reused]
    write('scope.json',dict(created_at=now(),replaces=str(PREVIOUS),model='Qwen/Qwen3.5-35B-A3B',local_only=False,
          backends=['http://127.0.0.1:18610','http://109.22.128.141:18600','http://109.22.128.149:18600'],scenarios=len(eligible),rounds=sum(r['rounds'] for r in inventory if r['status']=='queued'),
          per_arm_scenario_concurrency=12,per_arm_physical_concurrency=12,per_backend_physical_cap=8,combined_physical_cap=24,
          baseline=dict(temperature=.6,top_p=.95,top_k=20,presence_penalty=0,reused_scenarios=sorted(reused),remaining_scenarios=pending),
          method=dict(arm='hybrid_thought05',feedback_adapter='power_agent/clawarena_feedback_signal_round309.py',
             changed='Recognize official tool/subagent/exit/timeout errors and fresh user-bridge task notifications',
             recovery_window=1,recovery_temperature=1.,recovery_presence=.5,boundary=8192,
             after_natural_thought_close=dict(temperature=.6,top_p=.95,top_k=20,presence_penalty=0),manager_only=True,
             previous_method_results_reused=False,hidden_grading_and_round_verdicts_not_used=True),
          worker_pool='Identical fixedT0.6 Qwen llm/vlm; omni unavailable',main_reply_cap=24000,
          official_agent_loop_data_verifiers_unchanged=True,old_incomplete_base_results_not_used=True,
          blocked_scenarios=[r for r in inventory if r['status']=='blocked']))
    snapshot=DEST/'source';snapshot.mkdir(exist_ok=True)
    for folder,names in [('scripts',['run_clawarena_paired_round314.py','clawarena_paired_proxy_round314.py','clawarena_paired_proxy_round307.py','skillsbench_official_gateway_round310.py']),
                         ('power_agent',['clawarena_feedback_signal_round309.py','screen_feedback_signal_round167.py'])]:
        for name in names:shutil.copyfile(ROOT/folder/name,snapshot/name)
    # Materialize the complete queued run before waiting for its predecessor.
    for arm in ARMS:
        folder=DEST/arm;folder.mkdir(exist_ok=True)
        cfg=yaml.safe_load((PREVIOUS/arm/'config.yaml').read_text())
        for key in ('llm','vlm'):cfg['model_pool'][key]['api_base']=f'http://127.0.0.1:18724/{arm}/pool/v1'
        cfg['paths']['concurrency']=12
        (folder/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
        model=json.loads((PREVIOUS/arm/'main_model.json').read_text())
        model['main']['api_base']=f'http://127.0.0.1:18724/{arm}/main/v1'
        write(arm+'/main_model.json',model)
    if '--prepare-only' in sys.argv:return
    env=dict(os.environ)
    for key in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'):env.pop(key,None)
    env['NO_PROXY']='127.0.0.1,localhost';env['CATEAM_PROVIDER_TIMEOUT_SEC']='1200';env['CLAW_PAIRED_DEST']=str(DEST)
    skills=ROOT/'artifacts/skillsbench_official_round312_20261019'
    env['SKILLSBENCH_READINESS_FILES']=str(skills/'backend_readiness.json')+','+str(skills/'backend_readiness_149.json')
    gateway=subprocess.Popen([str(PYTHON),str(ROOT/'scripts/clawarena_paired_proxy_round314.py')],cwd=ROOT,
        env=env,stdout=(DEST/'gateway.log').open('a'),stderr=subprocess.STDOUT)
    children={}
    try:
        for _ in range(120):
            if gateway.poll() is not None:raise RuntimeError('Corrected gateway failed; see gateway.log')
            try:
                if httpx.get('http://127.0.0.1:18724/health',timeout=2,trust_env=False).status_code==200:break
            except httpx.TransportError:time.sleep(.5)
        else:raise RuntimeError('Corrected gateway startup timed out')
        preflight()
        for arm in ARMS:
            selected=pending if arm=='base' else eligible
            if not selected:continue
            folder=DEST/arm;folder.mkdir(exist_ok=True)
            cfg=yaml.safe_load((PREVIOUS/arm/'config.yaml').read_text())
            for key in ('llm','vlm'):cfg['model_pool'][key]['api_base']=f'http://127.0.0.1:18724/{arm}/pool/v1'
            cfg['paths']['concurrency']=12
            (folder/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
            model=json.loads((PREVIOUS/arm/'main_model.json').read_text());model['main']['api_base']=f'http://127.0.0.1:18724/{arm}/main/v1'
            write(arm+'/main_model.json',model)
            command=[str(PYTHON.parent/'clawarena-team'),'run','-d',str(DATA),'-t',','.join(selected),
                '--config',str(folder/'config.yaml'),'-m',json.dumps(model),'-c','12','-o',str(folder/'runs')]
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=(folder/'run.log').open('a'),stderr=subprocess.STDOUT)
            children[arm]=child;write(arm+'/launch.json',dict(started_at=now(),pid=child.pid,command=command))
        write('launch.json',dict(started_at=now(),controller_pid=os.getpid(),gateway_pid=gateway.pid,
             children={arm:p.pid for arm,p in children.items()},base_reused=len(reused),base_remaining=len(pending)))
        while any(child.poll() is None for child in children.values()):
            if gateway.poll() is not None:raise RuntimeError('Corrected gateway exited during evaluation')
            analyze(children);time.sleep(30)
        analyze(children);write('terminal.json',dict(finished_at=now(),exit_codes={arm:p.returncode for arm,p in children.items()}))
    finally:
        for child in children.values():
            if child.poll() is None:child.terminate()
        gateway.terminate();gateway.wait(timeout=15)

if __name__=='__main__':main()
