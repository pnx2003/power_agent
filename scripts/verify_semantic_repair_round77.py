"""Native binary LP alignment and independent executed error-repair mechanisms."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
from power_agent.semantic_repair_sampling_round77 import SemanticRepairLLM,VerifiedRecoveryMemory
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from research.sampling.power_sampling import _Usage
from scripts.shared_endpoint_actor_reservations import acquire,release


async def main(api,output):
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    path=Path(output);path.write_text(json.dumps(dict(phase='waiting_admission',pid=os.getpid(),endpoint=api)))
    claim=None
    while claim is None:
        claim=acquire(api,1,path.stem,'native-semantic-repair-probe')
        if claim is None:await asyncio.sleep(5)
    memory=VerifiedRecoveryMemory(ROOT/'artifacts/verified_public_recovery_memory_round77_20261013.json')
    model=SemanticRepairLLM(model_name='Qwen/Qwen3.6-35B-A3B',api_base=api,
        tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',alpha=1.,proposal_temperature=1.,
        mcmc_steps=0,block_count=1,max_tokens=1024,request_timeout_sec=180.,
        direct_action_mode=True,action_prefill_mode=True,local_prefix_tokens=0,
        local_selection_seed=20261077,bounded_thought_tokens=256,repair_mode='q0mh')
    model.configure_experience('',1.,1.);model.returned_budget=ReturnedTokenBudget(4096)
    metas=[]
    async def response(resp):
        await resp.aread();metas.append(resp.json()['meta_info'])
    model._client.event_hooks['response']=[response]
    usage=_Usage();checks=[]
    try:
        original=json.loads((ROOT/'artifacts/grounded_recovery_mechanism_round73_20261013.json').read_text())['checks']
        scenarios=[dict(state=c['state'],feedback=c['feedback'],actions=c['actions'],desired_index=0)for c in original]
        with tempfile.TemporaryDirectory(prefix='semantic-repair-')as tmp:
            for name,code,correct,unrelated in (
                ('syntax','if True\n    print("READY")\n',"sed -i 's/if True$/if True:/'", "sed -i 's/READY/OK/'"),
                ('type_value',"print('3' + 4)\n",'''sed -i "s/'3' + 4/int('3') + 4/"''', '''sed -i "s/+ 4/+ 5/"''')):
                file=Path(tmp)/(name+'.py');file.write_text(code)
                before=subprocess.run([sys.executable,str(file)],capture_output=True,text=True)
                actions=[correct+' '+str(file),'cat '+str(file),'python3 '+str(file),
                         unrelated+' '+str(file),correct+' '+str(Path(tmp)/'other.py')]
                subprocess.run(actions[0],shell=True,capture_output=True,check=True)
                after=subprocess.run([sys.executable,str(file)],capture_output=True,text=True)
                assert before.returncode!=0 and after.returncode==0
                scenarios.append(dict(state=name,feedback=before.stderr,actions=actions,desired_index=0,
                    actual_repair_verified=True,after=after.stdout))
            alignment=None
            for scenario in scenarios:
                model.repair_feedback=scenario['feedback']
                cases=memory.retrieve('Correct the observed error in the current program.',scenario['feedback'])
                values=[]
                for action in scenario['actions']:
                    ids=model.base_tokenizer.encode(action,add_special_tokens=False).ids[:128]
                    value=await model._candidate_potential(cases,ids,usage);values.append(value)
                    if alignment is None:
                        prefix=model.classification_ids(cases,model.base_tokenizer.decode(ids,skip_special_tokens=False))
                        yes=model.base_tokenizer.encode('YES',add_special_tokens=False).ids
                        no=model.base_tokenizer.encode('NO',add_special_tokens=False).ids
                        reference_yes=(await model._score_original_prefix(prefix,yes,usage))[0]
                        reference_no=(await model._score_original_prefix(prefix,no,usage))[0]
                        score=model.semantic_score_records[-1]
                        errors=[abs(reference_yes-score['yes_logprob']),abs(reference_no-score['no_logprob'])]
                        alignment=dict(yes_error=errors[0],no_error=errors[1],passed=max(errors)<1e-3)
                checks.append(dict(scenario,scores=values,cases=[c['task_name']for c in cases],
                    desired_edit_ranks_first=values[0]>max(values[1:]),
                    label_masses=[r['label_probability_mass']for r in model.semantic_score_records[-len(values):]]))
        accounting=dict(all_zero_output=sum(m['completion_tokens']for m in metas)==model.returned_budget.used==0,
            all_inputs_accounted=sum(m['prompt_tokens']for m in metas)==usage.prompt_tokens,
            score_request_count=len(metas)==usage.base_score_requests,
            one_request_per_candidate_plus_two_independent_alignment_scores=len(metas)==len(model.semantic_score_records)+2)
        proof=dict(phase='terminal',pid=os.getpid(),endpoint=api,alignment=alignment,checks=checks,accounting=accounting,
            passed=alignment['passed']and all(accounting.values())and all(c['desired_edit_ranks_first']for c in checks),
            score_requests=len(metas),score_input_tokens=usage.prompt_tokens,physical_output=0,
            scope='Native scoring and local error-directed modification gate; no task-success or calibrated value claim.',Fable_calls=0)
        path.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
    except Exception as error:
        path.write_text(json.dumps(dict(phase='terminal',passed=False,pid=os.getpid(),endpoint=api,
            error=type(error).__name__+': '+str(error),received_responses=len(metas)),indent=2)+'\n');raise
    finally:
        await model._client.aclose();release(claim['token'],'semantic_repair_probe_terminal')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--api',required=True);parser.add_argument('--output',required=True);args=parser.parse_args();asyncio.run(main(args.api,args.output))
