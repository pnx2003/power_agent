"""Offline artifact checks for registered conditional continuations."""
import ast
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
from scripts.replay_saved_regex_candidates_round286 import candidates,timeout
D=ROOT/'artifacts/same_prefix_sampling_round291_20261018'
OLD=ROOT/'artifacts/sampling_trajectory_diagnosis_round286_20261018/cases'
TASKS=ROOT.parent/'terminal-bench-2-1/tasks'


def read(p):return json.loads(Path(p).read_text())
def blocks(text):
    for start in re.finditer(r'(?m)^\s*python\w*[^\n]*<<\s*[\'"]?(\w+)[\'"]?\s*\n',text):
        end=re.search(r'(?m)^'+re.escape(start.group(1))+r'\s*$',text[start.end():])
        if end:yield text[start.end():start.end()+end.start()]


def replay(command,work):
    attempts=[]
    for code in blocks(command):
        try:tree=ast.parse(code)
        except SyntaxError:continue
        imports={n.name.split('.')[0] for node in ast.walk(tree) if isinstance(node,ast.Import) for n in node.names}
        imports|={node.module.split('.')[0] for node in ast.walk(tree) if isinstance(node,ast.ImportFrom) and node.module}
        if imports-{'json','struct','re','sqlite3','math'}:continue
        before=(work/'recover.json').read_text() if (work/'recover.json').exists() else None
        try:
            done=subprocess.run([sys.executable,'-I','-c',code.replace('/app/',str(work.resolve())+'/')],cwd=work,capture_output=True,text=True,timeout=5)
            error=done.stderr[-500:] if done.returncode else None
        except subprocess.TimeoutExpired:error='offline replay timeout'
        after=(work/'recover.json').read_text() if (work/'recover.json').exists() else None
        attempts.append(dict(changed=before!=after,error=error))
    return attempts


def main():
    parser=TerminusJSONPlainParser();fixtures={c['case']:c for c in read(D/'fixtures.json')}
    regexfix={}
    for node in ast.walk(ast.parse((TASKS/'regex-log/tests/test_outputs.py').read_text())):
        if isinstance(node,ast.Assign):
            for t in node.targets:
                if isinstance(t,ast.Name) and t.id in ['sample_logs','expected_dates']:regexfix[t.id]=ast.literal_eval(node.value)
    tree=ast.parse((TASKS/'sqlite-db-truncate/tests/test_outputs.py').read_text())
    expected=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='soln' for t in n.targets))
    expected={(r['word'],r['value']) for r in expected}
    signal.signal(signal.SIGALRM,timeout);records=[]
    for file in sorted(D.glob('runs/*/*/*/result.json')):
        cache=file.parent/'evaluation.json'
        if cache.exists():records.append(read(cache));continue
        result=read(file);case=fixtures[result['case']]
        row={k:result[k] for k in ['case','arm','repetition','host','complete','cost','stages','elapsed']}
        if result['complete']:
            text=''.join(read(file.parent/f'response{i+1}.json')['body']['text'] for i in range(len(result['stages'])))
            (file.parent/'decoded.txt').write_text(text)
            action_text=text.rsplit('</think>',1)[-1]
            action=parser.parse_response(action_text if result['role_stop'] else '')
            row.update(role_stop=result['role_stop'],diagnostic_cap_reached=result['diagnostic_cap_reached'],
                natural_thought_close=result['natural_thought_close'],parser_error=action.error,
                commands=len(action.commands),declared_complete=action.is_task_complete)
            checks=[]
            if case['task']=='regex-log':
                for command in action.commands:
                    for kind,pattern in candidates(command.keystrokes):
                        try:
                            signal.setitimer(signal.ITIMER_REAL,2.)
                            passed=re.findall(pattern,'\n'.join(regexfix['sample_logs']),re.MULTILINE)==regexfix['expected_dates'];error=None
                        except (re.error,TimeoutError) as e:passed=False;error=str(e)
                        finally:signal.setitimer(signal.ITIMER_REAL,0)
                        checks.append(dict(kind=kind,passes=passed,error=error))
                row.update(artifact_checks=checks,correct_literal_candidate=any(c['passes'] for c in checks),
                    correct_file_write=any(c['passes'] and c['kind']=='file_write' for c in checks),
                    artifact_assessed=bool(checks))
            if case['task']=='sqlite-db-truncate':
                work=file.parent/'offline';work.mkdir(exist_ok=True)
                shutil.copyfile(TASKS/'sqlite-db-truncate/environment/trunc.db',work/'trunc.db')
                if (work/'recover.json').exists():(work/'recover.json').unlink()
                previous=read(OLD/(case['source_arm']+'--sqlite-db-truncate.json'))
                reply=int(case['case'].split('-reply')[-1])
                for sample in previous['samples']:
                    if sample['sample_id']>=reply:break
                    for command in sample['commands']:replay(command['keystrokes'],work)
                changed=False
                for command in action.commands:
                    attempts=replay(command.keystrokes,work);checks.extend(attempts);changed|=any(x['changed'] for x in attempts)
                try:
                    rows=json.loads((work/'recover.json').read_text());matches=len(expected & {(r['word'],r['value']) for r in rows})
                except (FileNotFoundError,ValueError,KeyError,TypeError):matches=None
                row.update(replay_checks=checks,artifact_assessed=changed,matched_records=matches,
                    correct_file_write=changed and matches is not None and matches>6)
        else:row['error']=result.get('error')
        cache.write_text(json.dumps(row,indent=2)+'\n');records.append(row)
    groups={}
    for c in fixtures:
        groups[c]={}
        for arm in ['recovery_untruncated','early_switch_2048','native_thought_code_action']:
            rs=[r for r in records if r['case']==c and r['arm']==arm]
            groups[c][arm]=dict(completed=len(rs),http_complete=sum(r['complete'] for r in rs),
                correct_file_writes=sum(r.get('correct_file_write',False) for r in rs),
                artifact_assessed=sum(r.get('artifact_assessed',False) for r in rs),
                natural_thought_closes=sum(r.get('natural_thought_close',False) for r in rs),
                role_stops=sum(r.get('role_stop',False) for r in rs),
                capped=sum(r.get('diagnostic_cap_reached',False) for r in rs),
                cost={k:sum(r['cost'][k] for r in rs) for k in ['requests','responses','input_tokens','output_tokens']})
    summary=dict(completed=len(records),planned=112,groups=groups,records=records,
        scope='Conditional continuation diagnostic only. Offline static regex extraction and standalone stdlib Python replay are incomplete; unassessed actions are not failures. No hidden tests/answers provided to generation. Costs include every stage. No full-task score inferred. Forced recovery parameter intervention is distinct from original error trigger policy.')
    temp=D/'analysis.tmp';temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(D/'analysis.json')
    print(json.dumps(dict(completed=len(records),by_case={c:{a:{k:v for k,v in g.items() if k!='cost'} for a,g in arms.items()} for c,arms in groups.items()})))


if __name__=='__main__':main()
