"""Offline check of literal regexes already present in saved model actions."""
import ast
import json
from pathlib import Path
import re
import shlex
import signal
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser

ROOT=Path('/cpfs01/pnx/power_agent')
DEST=ROOT/'artifacts/sampling_trajectory_diagnosis_round286_20261018'


def candidates(command):
    result=[]
    for match in re.finditer(r'(?m)^\s*cat\s*>\s*/app/regex\.txt\s*<<\s*[\'"]?(\w+)[\'"]?\s*\n',command):
        end=re.search(r'(?m)^'+re.escape(match.group(1))+r'\s*$',command[match.end():])
        if end:
            result.append(('file_write',command[match.end():match.end()+end.start()].strip()))
    for line in command.splitlines():
        if '/app/regex.txt' in line and line.strip().startswith('echo '):
            try:
                args=shlex.split(line)
                if len(args)>2 and args[0]=='echo':result.append(('file_write',args[1]))
            except ValueError:pass
    blocks=[]
    try:
        args=shlex.split(command)
        if '-c' in args and args[0] in ['python','python3']:
            blocks.append(args[args.index('-c')+1])
    except ValueError:pass
    for match in re.finditer(r'(?m)^\s*python\w*[^\n]*<<\s*[\'"]?(\w+)[\'"]?\s*\n',command):
        end=re.search(r'(?m)^'+re.escape(match.group(1))+r'\s*$',command[match.end():])
        if end:blocks.append(command[match.end():match.end()+end.start()])
    for code in blocks:
        try:tree=ast.parse(code)
        except SyntaxError:continue
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['pattern','regex','regex_pattern','pattern_text'] for t in node.targets):
                try:value=ast.literal_eval(node.value)
                except (ValueError,TypeError):continue
                if isinstance(value,str) and len(value)>20:
                    result.append(('inline_literal',value))
    return result


def timeout(*_):
    raise TimeoutError('Offline regex check exceeded 2 seconds')


def main():
    source=ROOT.parent/'terminal-bench-2-1/tasks/regex-log/tests/test_outputs.py'
    tree=ast.parse(source.read_text());fixtures={}
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ['sample_logs','expected_dates']:
                    fixtures[target.id]=ast.literal_eval(node.value)
    parser=TerminusJSONPlainParser();records=[]
    signal.signal(signal.SIGALRM,timeout)
    for arm in ['length_thought_native','native_screen_feedback_recipe','round90_native']:
        case=json.loads((DEST/'cases'/(arm+'--regex-log.json')).read_text())
        for sample in case['samples']:
            action=parser.parse_response(sample['response'])
            for command in action.commands:
                for kind,pattern in candidates(command.keystrokes):
                    result=dict(arm=arm,sample_id=sample['sample_id'],kind=kind,pattern=pattern)
                    try:
                        signal.setitimer(signal.ITIMER_REAL,2.)
                        found=re.findall(pattern,'\n'.join(fixtures['sample_logs']),re.MULTILINE)
                        result.update(matches=found,passes_original_assertion=found==fixtures['expected_dates'])
                    except (re.error,TimeoutError) as error:
                        result.update(passes_original_assertion=False,error=str(error))
                    finally:signal.setitimer(signal.ITIMER_REAL,0)
                    records.append(result)
    summary=dict(original_test_source=str(source),records=records,
        by_arm={a:dict(extracted_candidates=sum(r['arm']==a for r in records),
            passing_candidates=[dict(sample_id=r['sample_id'],kind=r['kind']) for r in records if r['arm']==a and r['passes_original_assertion']])
            for a in ['length_thought_native','native_screen_feedback_recipe','round90_native']},
        new_model_calls=0,new_environment_calls=0,
        scope='Only literal patterns already generated in existing actions, checked against the exact original regex assertion. Static extraction is incomplete for dynamically constructed patterns; this is not proof no other intermediate solution existed. Original grades unchanged; no findings sent to actors.')
    (DEST/'regex_candidate_replay.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary['by_arm']))


if __name__=='__main__':
    main()
