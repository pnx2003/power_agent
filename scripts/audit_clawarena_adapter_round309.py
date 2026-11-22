"""Offline audit of the frozen round307 policy and replay of public session messages."""
import ast
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
from power_agent.screen_feedback_signal_round167 import ERROR_LINE
from power_agent.clawarena_feedback_signal_round309 import tool_error as corrected

ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/clawarena_team_paired_round307_20261019'
DEST=ROOT/'artifacts/clawarena_adapter_audit_round309_20261019';DEST.mkdir(exist_ok=True)
source=(RUN/'source/clawarena_paired_proxy_round307.py').read_text();tree=ast.parse(source)
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('tool_error','stage_parameters')]
namespace={'json':json,'ERROR_LINE':ERROR_LINE,'BOUNDARY':8192}
exec(compile(ast.Module(body=functions,type_ignores=[]),'frozen_round307','exec'),namespace)
old=namespace['tool_error'];params=namespace['stage_parameters']
counts=Counter();examples=[];by_scenario={}
for path in sorted((RUN/'thought05/runs').glob('*/s_*/sessions/main.jsonl')):
    messages=[];sid=path.parent.parent.name;local=Counter()
    for line in path.read_text().splitlines():
        row=json.loads(line);role=row.get('role')
        if role not in ('assistant','system','user','tool_result'):continue
        if role=='assistant':
            before,after=old(messages),corrected(messages)
            local['manager_replies']+=1;local['original_trigger_replies']+=bool(before);local['corrected_trigger_replies']+=bool(after)
            if after and not before:
                local['missed_trigger_replies']+=1
                if len(examples)<12:examples.append(dict(scenario=sid,errors=after[:3]))
        content=row.get('content','')
        if role=='tool_result' and '[subagent error]' in content:local['subagent_errors']+=1
        if role=='user' and "Hmm, the previous answer didn't quite land." in content:local['public_round_failure_feedback_messages']+=1
        for reminder in row.get('system_reminders',[]):content+='\n<system-reminder>'+reminder+'</system-reminder>'
        for notification in row.get('task_notifications',[]):content+='\n<task-notification>'+notification+'</task-notification>'
        messages.append(dict(role='tool' if role=='tool_result' else role,content=content))
    by_scenario[sid]=dict(local);counts.update(local)
ledger=[json.loads(line) for line in (RUN/'sampling_stages.jsonl').read_text().splitlines()]
phases=Counter();mismatches=[]
for reply in ledger:
    if reply['arm']!='thought05':continue
    for stage in reply['stages']:
        phase=stage['phase'];phases[phase]+=1
        expected=params('hybrid_thought05',reply['recovery'],phase!='action',stage['prefix_reply_tokens'])
        if stage['parameters']!=expected:mismatches.append(dict(reply_id=reply['reply_id'],stage=stage,expected=expected))
report=dict(at=datetime.now(timezone.utc).isoformat(),source_run=str(RUN),replay_counts=dict(counts),
    replay_by_scenario=by_scenario,missed_examples=examples,actual_stage_counts=dict(phases),stage_parameter_mismatches=mismatches,
    findings=[
        'Missing environment-specific error strings: official subagent/tool/path/timeout/nonzero-exit formats are not covered by the terminal regex.',
        'Missing user-role bridge notifications: original gateway reads only new tool-role messages.',
        'Sampling stage parameters match the original hybrid_thought05 implementation; unchanged natural think close and one-reply recovery window.',
        'Both worker pools intentionally stay fixed; ClawArena compares manager policy, unlike a hypothetical all-agent intervention.',
        'This run uses fixedT0.6 base; earlier round300 SkillsBench native_stats base usedT1. These are different controls.',
        'Visible previous-round correctness feedback is not used by the current or corrected detector; adding it would be a separate signal expansion.'
    ],corrected_adapter='power_agent/clawarena_feedback_signal_round309.py',
    deployed_to_running_experiment=False,new_experiment_started=False)
(DEST/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['replay_by_scenario','missed_examples']},ensure_ascii=False,indent=2))
print('EXAMPLES',json.dumps(examples[:4],ensure_ascii=False))
