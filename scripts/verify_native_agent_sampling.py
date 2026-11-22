"""Real frozen-model probabilities in a completely enumerable filesystem agent.

Three finite patch choices at each of three stages. This is a controlled law
experiment, not an open-vocabulary TB/SkillsBench performance estimate.
"""
import argparse
import itertools
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from tokenizers import Tokenizer
from scripts.verify_agent_sampling_theory import analyze_tree, normalize

ROOT = Path(__file__).resolve().parents[1]
CASES = {
 'arithmetic': [('offset', 'x + 2', ['x * 2','x + 2','x']),
                ('square', 'x * x', ['x + x','x ** 3','x * x']),
                ('clamp', 'max(0, x)', ['max(0, x)','min(0, x)','abs(x)'])],
 'strings': [('suffix', 's.endswith(".txt")', ['".txt" in s','s.endswith(".txt")','s.startswith(".txt")']),
             ('clean', 's.strip()', ['s.replace(" ", "")','s.strip()','s.lstrip()']),
             ('split', 's.split(",")', ['s.split()','s.split(";")','s.split(",")'])],
}


def run(host, case):
    outdir=ROOT/'artifacts'/f'agent_sampling_native_{case}_20261011';outdir.mkdir(exist_ok=True)
    tok=Tokenizer.from_file('/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B/tokenizer.json')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    table={}; metadata=[]; states={(): 'Initial file contains three placeholder functions.'}
    specs=CASES[case]; variable='x' if case=='arithmetic' else 's'
    def restore_and_check(prefix):
        body='\n'.join(f'def {name}({variable}):\n    return {options[prefix[i]] if i < len(prefix) else "None"}\n'
                        for i,(name,correct,options) in enumerate(specs))
        (outdir/'module.py').write_text(body)
        samples=[-3,0,1,2,5] if case=='arithmetic' else ['a.txt','.txtbak','a b',' a b ','a,b,c','']
        checks=[]
        for i,(name,correct,options) in enumerate(specs[:len(prefix)]):
            for sample in samples:
                expected=eval(correct, {}, {variable:sample})
                checks.append(f'assert m.{name}({sample!r}) == {expected!r}')
        # Load restored source, not Python's timestamp/size-based bytecode cache.
        # A rapid same-size patch otherwise reuses a different branch's code.
        (outdir/'check.py').write_text('import types\nfrom pathlib import Path\n'
            'm=types.SimpleNamespace()\nexec(compile(Path(__file__).with_name("module.py").read_text(),'
            '"module.py","exec"),m.__dict__)\n'+'\n'.join(checks)+'\n')
        check=subprocess.run([sys.executable,str(outdir/'check.py')],capture_output=True,text=True)
        return body, check.returncode==0
    for depth in range(3):
        for prefix in itertools.product(range(3),repeat=depth):
            body,_=restore_and_check(prefix)
            name,correct,options=specs[depth]
            # Goal is visible. No benchmark label or hidden verifier is used.
            goal='The expected expression is '+correct
            prompt=(f'<|im_start|>system\nYou are repairing a Python module. Choose one patch. '
                    f'Only output the label A, B, or C.\n<|im_end|>\n<|im_start|>user\n'
                    f'Current file:\n{body}\nRepair function {name}. {goal}.\n'
                    +'\n'.join(f'{label}: return {expr}' for label,expr in zip('ABC',options))
                    +'\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n')
            ids=tok.encode(prompt,add_special_tokens=False).ids
            candidate_ids=[tok.encode(label,add_special_tokens=False).ids for label in 'ABC']
            assert all(len(a)==1 for a in candidate_ids)
            payload=dict(input_ids=[ids+a for a in candidate_ids],sampling_params=dict(
                max_new_tokens=1,temperature=1.,top_p=1.,top_k=-1,sampling_seed=20261011),
                return_logprob=True,logprob_start_len=len(ids)-1)
            req=urllib.request.Request(f'http://109.22.128.{host}:18600/generate',
                data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            started=time.monotonic()
            with opener.open(req,timeout=240) as resp: data=json.load(resp)
            logps=[]
            for choice,row in zip(candidate_ids,data):
                prefill=row['meta_info']['input_token_logprobs']
                assert prefill[-1][1]==choice[0]
                logps.append(prefill[-1][0])
            probs=normalize([math.exp(p-max(logps)) for p in logps]).tolist()
            table[prefix]=probs
            metadata.append(dict(prefix=list(prefix),probabilities=probs,native_logprobs=logps,
                elapsed_sec=time.monotonic()-started,prompt_tokens=len(ids)))
            (outdir/'probabilities.json').write_text(json.dumps(metadata,indent=2)+'\n')
            print(json.dumps(dict(host=host,case=case,prefix=prefix,probabilities=probs)),flush=True)
    reward={}; restore_checks=0
    for s in itertools.product(range(3),repeat=3):
        body,passed=restore_and_check(s); reward[s]=float(passed)
        _, repeated=restore_and_check(s); assert passed==repeated;restore_checks+=1
    analysis=analyze_tree(table,reward,3,repetitions=300)
    result=dict(host=host,case=case,analysis=analysis,model_requests=len(metadata),
        scored_candidates=3*len(metadata),restore_checks=restore_checks,
        model='Qwen3.6-35B-A3B frozen existing server',
        action_space='Normalized native probabilities on A/B/C only; all 27 filesystem trajectories enumerated.',
        instructions='Public expressions and assertions; closed-world diagnostic only.')
    (outdir/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='analysis'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',type=int,required=True);p.add_argument('--case',choices=CASES,required=True)
    a=p.parse_args();run(a.host,a.case)
