"""Replay generated numerical actions locally; no grader output sent to model."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import numpy as np

D=Path('/cpfs01/pnx/power_agent/artifacts/same_prefix_sampling_round291_20261018')
ALLOWED={'numpy','scipy','math','json','warnings'}


def allowed(code):
    try:tree=ast.parse(code)
    except SyntaxError:return False
    imports={n.name.split('.')[0] for node in ast.walk(tree) if isinstance(node,ast.Import) for n in node.names}
    imports|={node.module.split('.')[0] for node in ast.walk(tree) if isinstance(node,ast.ImportFrom) and node.module}
    return not (imports-ALLOWED)


def run_one(file):
    dest=file.parent/'distribution_replay.json'
    if dest.exists():return json.loads(dest.read_text())
    row=json.loads(file.read_text());text=(file.parent/'decoded.txt').read_text().rsplit('</think>',1)[-1]
    # Evaluation already uses the original harness parser; extract its JSON object for commands.
    match=re.search(r'```json\s*([\s\S]*?)```',text)
    try:action=json.loads(match.group(1) if match else text.strip().removesuffix('<|im_end|>').strip())
    except ValueError:action={}
    if not row.get('role_stop'):action={}
    work=file.parent/'distribution_offline';work.mkdir(exist_ok=True);executions=[];writes=[]
    for command in action.get('commands',[]):
        text=command['keystrokes'];spans=[]
        for start in re.finditer(r'(?m)^\s*cat\s*>\s*(/app/[\w.-]+)\s*<<\s*[\'"]?(\w+)[\'"]?\s*\n',text):
            end=re.search(r'(?m)^'+re.escape(start.group(2))+r'\s*$',text[start.end():])
            if not end:continue
            code=text[start.end():start.end()+end.start()];name=Path(start.group(1)).name
            (work/name).write_text(code.replace('/app/',str(work.resolve())+'/'));writes.append(name)
            spans.append((start.start(),start.end()+end.end()))
        cleaned=text
        for a,b in reversed(spans):cleaned=cleaned[:a]+'\n'+cleaned[b:]
        snippets=[]
        for start in re.finditer(r'(?m)^\s*python\w*[^\n]*<<\s*[\'"]?(\w+)[\'"]?\s*\n',cleaned):
            end=re.search(r'(?m)^'+re.escape(start.group(1))+r'\s*$',cleaned[start.end():])
            if end:snippets.append(cleaned[start.end():start.end()+end.start()])
        for line in cleaned.splitlines():
            try:args=shlex.split(line)
            except ValueError:continue
            if len(args)==2 and args[0] in ['python','python3']:
                name=Path(args[1]).name
                if (work/name).exists():snippets.append((work/name).read_text())
        for code in snippets:
            if not allowed(code):executions.append(dict(assessed=False,reason='outside numerical Python subset'));continue
            try:
                proc=subprocess.run([sys.executable,'-I','-c',code.replace('/app/',str(work.resolve())+'/')],cwd=work,capture_output=True,text=True,timeout=15,
                    env={'PATH':'/usr/local/bin:/usr/bin:/bin','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
                executions.append(dict(assessed=True,returncode=proc.returncode,stdout=proc.stdout[-2000:],stderr=proc.stderr[-500:]))
            except subprocess.TimeoutExpired:executions.append(dict(assessed=True,timeout=True))
    artifact=work/'dist.npy';checks={};stats={}
    if artifact.exists():
        try:
            p=np.load(artifact,allow_pickle=False);checks.update(shape=p.ndim==1 and p.size==150000,finite=bool(np.isfinite(p).all()),positive=bool((p>0).all()),max_le_one=bool((p<=1).all()),sum=bool(abs(p.sum()-1.)<1e-5))
            p=p/p.sum();kf=float(np.sum(p*np.log(p))+np.log(p.size));kb=float(-np.log(p.size)-np.mean(np.log(p)))
            checks.update(kl_forward=abs(kf-10)<=1e-3,kl_backward=abs(kb-10)<=1e-3);stats=dict(kl_forward=kf,kl_backward=kb)
        except Exception as error:stats=dict(error=repr(error))
    result=dict(case=row['case'],arm=row['arm'],repetition=row['repetition'],generated_files=writes,
        executions=executions,artifact_created=artifact.exists(),checks=checks,stats=stats,
        passes_original_numerical_assertions=bool(checks) and all(checks.values()),
        scope='Local numerical action subset only, not original container/full-task score. Unassessed scripts and absent artifacts may require more actions. Original constraints reproduced offline; no test feedback returned to actor.')
    dest.write_text(json.dumps(result,indent=2)+'\n');return result


def main():
    files=[p for p in D.glob('runs/distribution-search-boundary8192/*/*/result.json') if (p.parent/'decoded.txt').exists()]
    with ThreadPoolExecutor(max_workers=8) as pool:records=list(pool.map(run_one,files))
    result=dict(records=records,by_arm={a:dict(continuations=sum(r['arm']==a for r in records),artifacts=sum(r['arm']==a and r['artifact_created'] for r in records),passing=sum(r['arm']==a and r['passes_original_numerical_assertions'] for r in records)) for a in ['recovery_untruncated','early_switch_2048','native_thought_code_action']})
    (D/'distribution_replay_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['by_arm']))


if __name__=='__main__':main()
