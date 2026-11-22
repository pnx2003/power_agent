"""Checkpoint the Claw tail and hand the shared campaign to TerminalBench tuning."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path('/cpfs01/pnx/power_agent')
R=ROOT/'artifacts/research_supplement_round326_20261021'
AUDIT=R/'analysis_round345'
FIRST=['172_terminalbench_method_explore_first_s111',
       '181_terminalbench_method_explore_first_b256_s111',
       '182_terminalbench_method_explore_first_b1024_s111',
       '183_terminalbench_method_explore_first_b8192_s111',
       '174_terminalbench_method_explore_mild_s111',
       '173_terminalbench_method_explore_cool_action_s111',
       '192_terminalbench_method_explore_first_s222',
       '191_terminalbench_method_explore_first_b256_s222',
       '193_terminalbench_method_explore_first_b1024_s222',
       '194_terminalbench_method_explore_first_b8192_s222']


def main():
    from clawarena_team.scoring.report import collect_scenario_metadata,build_run_report
    AUDIT.mkdir(exist_ok=True)
    path=R/'plan.json';before=json.loads(path.read_text())
    if 'terminal_priority_round345' in before:print('Already prioritized');return
    status=json.loads((R/'progress.json').read_text())
    assert status['job']=='160_clawarena_method_explore_first_s111'
    controller=status['pid'];child=status['child_pid'];gateway=status['gateway_pid']
    os.kill(controller,signal.SIGSTOP)
    os.kill(child,signal.SIGSTOP)
    folder=R/'jobs'/status['job']
    rows,_=collect_scenario_metadata([folder/'runs'])
    report,markdown=build_run_report(status['job'],rows)
    (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (folder/'report.md').write_text(markdown)
    deferred=next(j for j in before['jobs'] if j['id']==status['job'])
    finished=[]
    for j in before['jobs']:
        t=R/'jobs'/j['id']/'terminal.json'
        if t.exists() and json.loads(t.read_text())['phase']=='finished':finished.append(j)
    by_id={j['id']:j for j in before['jobs']}
    priority=[by_id[name] for name in FIRST]
    selected={j['id'] for j in finished+priority}|{deferred['id']}
    paused_native=[j for j in before['jobs'] if j['policy']=='fixed_native' and j['id'] not in selected]
    selected.update(j['id'] for j in paused_native)
    other_terminal=[j for j in before['jobs'] if j['benchmark']=='terminalbench' and j['id'] not in selected]
    other_terminal.sort(key=lambda j:not j['policy'].startswith('method'))
    selected.update(j['id'] for j in other_terminal)
    plan=dict(before,jobs=finished+priority+other_terminal+[j for j in before['jobs'] if j['id'] not in selected])
    plan['terminal_priority_round345']=dict(at=time.time(),priority=FIRST,base_remains_paused=True,
        diagnostic_tasks=24,seeds=[111,222],per_backend_concurrency=8,
        knobs='Length thresholds256/512/1024/8192; mild recovery; action T0.8.',
        deferred_claw_job=deferred,claw_completed_scenarios=len(rows),deferred_native_base_jobs=paused_native,
        note='Preserve all finished Claw metadata; unfinished scene has no assigned zero. Resume it only after Terminal tuning priority is lifted.')
    (R/'plan_before_round345.json').write_text(json.dumps(before,ensure_ascii=False,indent=2)+'\n')
    tmp=R/'plan.priority345.tmp';tmp.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
    table=subprocess.check_output(['ps','-eo','pid=,ppid=,pgid='],text=True)
    processes={int(p):dict(parent=int(q),group=int(g)) for p,q,g in (line.split() for line in table.splitlines())}
    descendants={child}
    while True:
        found={p for p,v in processes.items() if v['parent'] in descendants}
        if found<=descendants:break
        descendants.update(found)
    controller_group=os.getpgid(controller)
    for pid in sorted(descendants,reverse=True):
        try:
            group=processes[pid]['group']
            if group!=controller_group:os.killpg(group,signal.SIGTERM)
            else:os.kill(pid,signal.SIGTERM)
            os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:pass
    try:os.kill(gateway,signal.SIGTERM)
    except ProcessLookupError:pass
    time.sleep(2)
    for pid in descendants|{gateway}:
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:pass
    (folder/'terminal.json').write_text(json.dumps(dict(at=time.time(),phase='paused',
        completed_units=len(rows),planned_units=len(deferred['tasks']),
        pending=sorted(set(deferred['tasks'])-{r['scenario_id'] for r in rows}),
        reason='User prioritizes TerminalBench tuning.',unknown_not_zero=True),indent=2)+'\n')
    progress=json.loads((folder/'progress.json').read_text());progress.update(phase='paused',reason='TerminalBench priority')
    (folder/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
    os.kill(controller,signal.SIGKILL)
    receipt=dict(at=time.time(),old_controller=controller,old_claw_process=child,
        completed_claw_scenarios_preserved=len(rows),next_job=FIRST[0],active_jobs=len(plan['jobs']),
        supervisor_restarts_campaign=True,base_paused=True)
    (AUDIT/'handoff.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
