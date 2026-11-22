"""Replay saved stdlib-only recovery snippets on the unchanged public fixture."""
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
DEST=ROOT/'artifacts/sampling_trajectory_diagnosis_round286_20261018'
TASK=ROOT.parent/'terminal-bench-2-1/tasks/sqlite-db-truncate'


def main():
    tree=ast.parse((TASK/'tests/test_outputs.py').read_text())
    expected=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                  and any(isinstance(t,ast.Name) and t.id=='soln' for t in n.targets))
    expected={(r['word'],r['value']) for r in expected}
    records=[]
    for arm in ['length_thought_native','native_screen_feedback_recipe','round90_native']:
        case=json.loads((DEST/'cases'/(arm+'--sqlite-db-truncate.json')).read_text())
        work=DEST/'sqlite_offline_replay'/arm
        work.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(TASK/'environment/trunc.db',work/'trunc.db')
        output=work/'recover.json'
        if output.exists():output.unlink()
        for sample in case['samples']:
            for command in sample['commands']:
                text=command['keystrokes']
                for start in re.finditer(r'(?m)^\s*python\w*[^\n]*<<\s*[\'"]?(\w+)[\'"]?\s*\n',text):
                    end=re.search(r'(?m)^'+re.escape(start.group(1))+r'\s*$',text[start.end():])
                    if not end:continue
                    code=text[start.end():start.end()+end.start()]
                    try:program=ast.parse(code)
                    except SyntaxError:continue
                    imports={name.name.split('.')[0] for node in ast.walk(program) if isinstance(node,ast.Import) for name in node.names}
                    imports|={node.module.split('.')[0] for node in ast.walk(program) if isinstance(node,ast.ImportFrom) and node.module}
                    if imports-{'json','struct','re','sqlite3'}:continue
                    before=output.read_text() if output.exists() else None
                    code=code.replace('/app/',str(work.resolve())+'/')
                    completed=subprocess.run([sys.executable,'-I','-c',code],cwd=work,
                        capture_output=True,text=True,timeout=5)
                    after=output.read_text() if output.exists() else None
                    if after is None:continue
                    try:
                        rows=json.loads(after)
                        matches=expected & {(r['word'],r['value']) for r in rows}
                    except (ValueError,KeyError,TypeError):continue
                    records.append(dict(arm=arm,sample_id=sample['sample_id'],returncode=completed.returncode,
                        artifact_changed=after!=before,matched_original_expected_records=len(matches),
                        passes_original_assertion=len(matches)>6,output_rows=len(rows)))
    result=dict(records=records,by_arm={arm:dict(
        changed_artifacts=[r for r in records if r['arm']==arm and r['artifact_changed']],
        passing_intermediate_samples=[r['sample_id'] for r in records if r['arm']==arm and r['artifact_changed'] and r['passes_original_assertion']])
        for arm in ['length_thought_native','native_screen_feedback_recipe','round90_native']},
        new_model_calls=0,new_environment_calls=0,
        scope='Existing stdlib-only standalone Python actions replayed on a local copy of the unchanged public trunc.db fixture. Paths remapped into the diagnostic directory; exact original set-intersection assertion applied. Other shell actions not replayed, original scores unchanged, no findings sent to actors.')
    (DEST/'sqlite_candidate_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result['by_arm']))


if __name__=='__main__':main()
