"""Apply the public-feedback repair only to scenarios where decisions changed."""
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import httpx
from clawarena_team.scoring.report import collect_scenario_metadata,build_run_report,paper_composite_from_legacy

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign
from power_agent.clawarena_feedback_signal_round309 import tool_error as old_errors
from power_agent.clawarena_feedback_round328 import tool_error as fixed_errors
from power_agent.clawarena_costs_round328 import physical_costs

ORIGINAL=ROOT/'artifacts/clawarena_team_method_round325_20261021'
RESEARCH=ROOT/'artifacts/research_supplement_round326_20261021'
D=ROOT/'artifacts/clawarena_method_affected_round329_20261021'
PORT=18730


def records(path):
    if not path.exists():return []
    with path.open() as stream:
        return [json.loads(l) for l in stream if l.endswith('\n')]


def affected_scenarios(runs):
    counts=Counter()
    for p in runs.glob('*/s_*/work/sessions/main.jsonl'):
        messages=[]
        for row in records(p):
            role=row.get('role')
            if role not in ('system','user','assistant','tool_result'):continue
            if role=='assistant' and bool(old_errors(messages))!=bool(fixed_errors(messages)):
                counts[p.parents[2].name]+=1
            content=row.get('content','')
            content+=''.join('\n<system-reminder>'+s+'</system-reminder>' for s in row.get('system_reminders',[]))
            content+=''.join('\n<task-notification>'+s+'</task-notification>' for s in row.get('task_notifications',[]))
            messages.append(dict(role='tool' if role=='tool_result' else role,content=content))
    return dict(sorted(counts.items()))


def write(name,value):
    campaign.write(D/name,value)


def predecessor_ready():
    if not (ORIGINAL/'terminal.json').exists():return False
    try:
        health=httpx.get('http://127.0.0.1:18726/health',trust_env=False,timeout=3).json()
        return not any(health['active'].values())
    except httpx.ConnectError:
        return True


def prepare():
    D.mkdir(exist_ok=True)
    if (D/'launch.json').exists():raise RuntimeError('Correction run is already launched')
    affected=affected_scenarios(ORIGINAL/'thought05/runs')
    write('scope.json',dict(at=campaign.now(),feedback_revision='round328',
        initial_affected=affected,selection='Only public feedback windows whose recovery decision changes; no reward selection.',
        rescan_after_original_finishes=True,rerun_unit='Whole multi-round scenario with a fresh workspace and history',
        no_best_of_selection=True,retain_unaffected_results=True,baseline_reruns=0,
        sampling='Original hybrid_thought05; only public error recognition changes.',
        official_tasks_prompts_verifiers_limits_unchanged=True,per_backend_concurrency=8,
        predecessor=str(ORIGINAL)))
    shutil.copyfile(ORIGINAL/'inventory.json',D/'inventory.json')
    campaign.write(RESEARCH/'correction_queue_round329.json',dict(at=campaign.now(),directory=str(D),
        phase='queued_before_remaining_supplement_jobs',initial_affected=affected))
    write('launch.json',dict(at=campaign.now(),controller_pid=os.getpid(),predecessor=str(ORIGINAL)))
    campaign.write(ROOT/'artifacts/clawarena_correction_current_run.json',dict(
        at=campaign.now(),controller_pid=os.getpid(),directory=str(D),initial_affected=affected))
    pointer=ROOT/'artifacts/clawarena_current_run.json'
    current=json.loads(pointer.read_text());current['correction_directory']=str(D)
    campaign.write(pointer,current)
    for name in ['scripts/run_clawarena_affected_round329.py','scripts/clawarena_paired_proxy_round314.py',
        'scripts/clawarena_paired_proxy_round307.py','scripts/run_research_supplement_round326.py',
        'power_agent/clawarena_feedback_signal_round309.py','power_agent/clawarena_feedback_round328.py',
        'power_agent/clawarena_history_round324.py','power_agent/clawarena_costs_round328.py',
        'tests/test_clawarena_affected_round329.py']:
        target=D/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    return affected


def preflight():
    tools=[dict(type='function',function=dict(name='Bash',description='Execute a shell command.',
        parameters=dict(type='object',properties=dict(command=dict(type='string')),required=['command'])))]
    messages=[dict(role='user',content='Use Bash to run ffmpeg -version. If the tool reports an error, use Bash to run true once. Then reply done. Use one command per reply.')]
    url=f'http://127.0.0.1:{PORT}/thought05/main/v1/chat/completions'
    with httpx.Client(trust_env=False,timeout=180) as client:
        for turn in range(3):
            response=client.post(url,json=dict(model='Qwen/Qwen3.5-35B-A3B',messages=messages,tools=tools,max_tokens=2048))
            response.raise_for_status()
            message=response.json()['choices'][0]['message']
            calls=message.get('tool_calls') or []
            if turn<2 and not calls:raise RuntimeError('Correction preflight did not exercise a tool round trip')
            if not calls:break
            message.pop('reasoning_content',None)
            messages.append(message)
            text=('exit=0\n--- stdout ---\n[out#0 @ 0x1] Error initializing the muxer for /tmp/output.wav: Invalid argument\n--- stderr ---\n'
                  if turn==0 else 'exit=0\n--- stdout ---\nOK\n--- stderr ---\n')
            messages.extend(dict(role='tool',tool_call_id=c['id'],content=text) for c in calls)
    stages=records(D/'sampling_stages.jsonl')
    if [r['recovery'] for r in stages]!=[False,True,False]:
        raise RuntimeError('Corrected feedback must affect exactly the next reply')
    for r in stages:
        if r['feedback_revision']!='round328':raise RuntimeError('Wrong feedback revision')
        if r['stages'][-1]['parameters']['temperature']!=.6:raise RuntimeError('Action temperature changed')
    write('preflight/result.json',dict(at=campaign.now(),passed=True,recovery_windows=[False,True,False],
        action_temperature=.6,feedback_revision='round328'))
    for name in ['physical_calls.jsonl','sampling_stages.jsonl','clawarena_history_normalization.jsonl','clawarena_reasoning_history.jsonl']:
        path=D/name
        if path.exists():path.replace(D/'preflight'/name)


def merge_results(affected):
    old,old_info=collect_scenario_metadata([ORIGINAL/'thought05/runs'])
    new,new_info=collect_scenario_metadata([D/'runs'])
    old={r['scenario_id']:r for r in old};new={r['scenario_id']:r for r in new}
    inventory=json.loads((D/'inventory.json').read_text())
    eligible=[r['scenario_id'] for r in inventory if r['status']=='queued']
    selected=[];sources={};versions={};missing=[]
    for sid in eligible:
        lookup=new if sid in affected else old
        info=new_info if sid in affected else old_info
        if sid not in lookup:
            missing.append(sid);continue
        selected.append(lookup[sid]);sources[sid]=info['sources'][sid]
        versions[sid]='round328_corrected_rerun' if sid in affected else 'round309_retained_no_observed_decision_change'
    combined=D/'combined';combined.mkdir(exist_ok=True)
    if selected:
        report,markdown=build_run_report('clawarena-selective-feedback-repair-round329',selected)
        campaign.write(combined/'report.json',report)
        (combined/'report.md').write_text(markdown)
    else:report=None
    progress=dict(at=campaign.now(),phase='finished' if not missing else 'needs_attention',
        planned_scenarios=len(eligible),planned_rounds=sum(r['rounds'] for r in inventory if r['status']=='queued'),
        completed_scenarios=len(selected),evaluated_rounds=sum(len(r['rounds']) for r in selected),
        passed_rounds=sum(bool(q['passed']) for r in selected for q in r['rounds']),
        paper_sms=paper_composite_from_legacy(report['composite'])['SMS'] if report else None,
        pending_scenarios=missing,metadata_sources=sources,feedback_revisions=versions,
        rerun_scenarios=list(affected),retained_scenarios=[s for s in sources if s not in affected],
        no_best_of_selection=True,incomplete_not_counted_as_zero=True)
    campaign.write(combined/'progress.json',progress)
    campaign.write(combined/'provenance.json',dict(at=campaign.now(),affected=affected,
        original_directory=str(ORIGINAL),corrected_directory=str(D),versions=versions,
        selection='Use the first completed corrected scenario regardless of score; never fall back to an old affected score.'))
    # Compare only matching completed scenarios against the corrected Base.
    base_dir=RESEARCH/'jobs/01_clawarena_fixed_base_s111'
    base,_=collect_scenario_metadata([base_dir/'runs']);base={r['scenario_id']:r for r in base}
    matched=[r['scenario_id'] for r in selected if r['scenario_id'] in base]
    comparison=dict(at=campaign.now(),matched_scenarios=matched,scores={})
    for arm,rows in [('base',[base[s] for s in matched]),('method',[r for r in selected if r['scenario_id'] in base])]:
        if rows:
            rep,_=build_run_report('matched-'+arm,rows)
            comparison['scores'][arm]=dict(paper=paper_composite_from_legacy(rep['composite']),
                passed=rep['rounds_pass'],rounds=rep['rounds_total'])
    campaign.write(combined/'comparison_with_base.json',comparison)
    return progress


def main():
    affected=prepare()
    try:
        while not predecessor_ready():
            write('progress.json',dict(at=campaign.now(),phase='waiting_for_original_method',
                controller_pid=os.getpid(),initial_affected=affected,baseline_reruns=0))
            time.sleep(30)
        affected=affected_scenarios(ORIGINAL/'thought05/runs')
        write('affected_final.json',dict(at=campaign.now(),affected=affected,task_scores_used=False))
        job=dict(id='method_feedback_repair_round329',benchmark='clawarena',policy='method',
            tasks=list(affected),feedback_revision='round328',seed=None)
        write('job.json',job)
        campaign.D=D;campaign.PORT=PORT
        if affected:
            env=campaign.environment(D)
            env['CLAW_FEEDBACK_REVISION']='round328'
            with (D/'gateway.log').open('a') as log:
                gateway=subprocess.Popen([str(campaign.PYTHON),str(ROOT/'scripts/clawarena_paired_proxy_round314.py')],
                    cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(120):
                    if gateway.poll() is not None:raise RuntimeError('Corrected gateway exited')
                    try:
                        health=httpx.get(f'http://127.0.0.1:{PORT}/health',trust_env=False,timeout=2).json()
                        if health.get('feedback_revision')=='round328':break
                    except httpx.ConnectError:pass
                    time.sleep(.5)
                else:raise RuntimeError('Corrected gateway failed to become ready')
                preflight()
                status=dict(at=campaign.now(),phase='running',controller_pid=os.getpid(),
                    feedback_revision='round328',planned_scenarios=len(affected),affected=affected,
                    baseline_reruns=0,gateway_pid=gateway.pid)
                write('progress.json',status)
                result=campaign.claw_job(D,job,env,status)
            finally:
                gateway.terminate();gateway.wait(timeout=30)
        progress=merge_results(affected)
        calls=records(D/'physical_calls.jsonl')
        write('physical_costs_round328.json',dict(at=campaign.now(),**physical_costs(calls)))
        write('terminal.json',dict(at=campaign.now(),phase=progress['phase'],
            rerun_scenarios=list(affected),missing=progress['pending_scenarios']))
        write('progress.json',dict(progress,controller_pid=os.getpid(),correction_directory=str(D)))
        campaign.write(ROOT/'artifacts/clawarena_current_run.json',dict(at=campaign.now(),directory=str(D/'combined'),
            controller_pid=os.getpid(),evaluation='selective_feedback_repair',correction_directory=str(D)))
    except Exception as exc:
        write('terminal.json',dict(at=campaign.now(),phase='failed',error=repr(exc)))
        write('progress.json',dict(at=campaign.now(),phase='needs_attention',error=repr(exc)))
        raise


if __name__=='__main__':main()
