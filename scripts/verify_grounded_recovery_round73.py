"""Observable micro-environments distinguish attached edits from reads."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from power_agent.grounded_repair_sampling_round73 import GroundedRepairMemory


def main():
    memory=GroundedRepairMemory(ROOT/'artifacts/grounded_full_recovery_memory_round73_20261013.json')
    checks=[]
    with tempfile.TemporaryDirectory(prefix='grounded-recovery-') as tmp:
        directory=Path(tmp);directory.chmod(0o755)
        target=directory/'reports'
        try:
            list(target.iterdir())
        except FileNotFoundError as error:
            feedback=type(error).__name__+': '+str(error)
        actions=[f'mkdir -p {target}',f'cat {target}',f'mkdir -p {directory}/other',
                 f'cat {target} && mkdir -p {directory}/other',f'cat {target} > {directory}/other']
        cases=memory.retrieve('Write processed reports in the requested output directory.',feedback)
        scores=[memory.compatibility(cases,action,feedback)for action in actions]
        subprocess.run(['mkdir','-p',str(target)],check=True)
        checks.append(dict(state='missing_directory',feedback=feedback,actions=actions,scores=scores,
            case_names=[c['task_name']for c in cases],actual_repair=target.is_dir(),
            passed=bool(cases)and scores[0]>0 and all(s==0 for s in scores[1:])and target.is_dir()))
        script=directory/'run.sh';script.write_text('#!/bin/sh\nprintf READY\n');script.chmod(0o644)
        try:
            subprocess.run([str(script)],user=65534,group=65534,capture_output=True,check=True)
        except PermissionError as error:
            feedback=type(error).__name__+': '+str(error)
        actions=[f'chmod +x {script}',f'cat {script}',f'chmod +x {directory}/other']
        cases=memory.retrieve('Run the executable pipeline script.',feedback)
        scores=[memory.compatibility(cases,action,feedback)for action in actions]
        subprocess.run(['chmod','+x',str(script)],check=True)
        after=subprocess.run([str(script)],user=65534,group=65534,capture_output=True,text=True)
        checks.append(dict(state='permission',feedback=feedback,actions=actions,scores=scores,
            case_names=[c['task_name']for c in cases],actual_repair=after.returncode==0 and after.stdout=='READY',
            passed=bool(cases)and scores[0]>0 and scores[1:]==[0,0]and after.stdout=='READY'))
        before=subprocess.run([sys.executable,'-I','-S','-c','import websockets'],capture_output=True,text=True)
        feedback=before.stderr
        actions=['python3 -m pip install websockets','python3 -c "import websockets"',
                 'python3 -m pip install unrelated_package']
        cases=memory.retrieve('Install and use the websocket Python module.',feedback)
        scores=[memory.compatibility(cases,action,feedback)for action in actions]
        checks.append(dict(state='missing_module',feedback=feedback,actions=actions,scores=scores,
            case_names=[c['task_name']for c in cases],actual_missing_module_observed=before.returncode!=0,
            candidate_commands_executed=False,
            passed=bool(cases)and before.returncode!=0 and scores[0]>0 and scores[1:]==[0,0]))
    result=dict(passed=all(c['passed']for c in checks),checks=checks,
        source_cases=len(memory.cases),scope='Public local repair mechanism; not TB2.1 task success.',
        model_calls=0,current_task_grades_used=False)
    (ROOT/'artifacts/grounded_recovery_mechanism_round73_20261013.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
