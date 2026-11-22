"""Reproduce actual fitting-gate faults without actor/VM calls or reward edits."""
import json,sys,tempfile
from pathlib import Path
sys.path.insert(0,'/cpfs01/pnx/power_agent')
from scripts.paired_external_collection_support import ROOT,head_pair_validity,official_verifier_evidence

def pair(directory):
    prefix=directory/'prefix.json';suffix=directory/'history.json'
    prefix.write_text(json.dumps({'turns':[{'public':'prefix'}]}));suffix.write_text(json.dumps([{'public':'prefix'}]))
    resources={'Memory':2147483648,'NanoCpus':1000000000}
    response={'prompt_token_ids':[1,2,3],'extra':{'context_budget':{'continuation_prefix_tokens':0}}}
    return dict(head_barrier_status='committed',head_records={str(k):{'response':response} for k in (0,1)},
        public_prefix_path=str(prefix),secondary_public_history=str(suffix),
        primary_resources=resources,secondary_resources=resources,branch_resource_states=[{'used':10,'limit':110},{'used':20,'limit':120}],
        common_remaining_tokens=100,both_actors_done=True,primary_verifier_result={'rewards':{'reward':0.}},
        secondary_verifier_result={'rewards':{'reward':1.}},verifier_start_after_both_actor_stop=True,
        first_verifier_start_monotonic=4.,primary_sampler_stop_monotonic=3.,secondary_actor_stop_monotonic=2.),dict(passed=True,original_resources=resources)

def evidence(directory,text,ctrf=None):
    for base in (directory,directory/'secondary'):
        output=base/'verifier';output.mkdir(parents=True,exist_ok=True)
        (output/'test-stdout.txt').write_text(text)
        if ctrf is not None:(output/'ctrf.json').write_text(json.dumps({'results':{'summary':ctrf}}))

def main():
    rows=[]
    cases=[('missing_both_files',None,None,False),
        ('missing_official_path_zero_tests','ERROR: file or directory not found: /tests/test_final_state.py\ncollected 0 items\nno tests ran in 0.00s\n',{'tests':0,'passed':0,'failed':0},False),
        ('official_runtime_UnboundLocalError','collected 1 item\n/verifier/test_utils.py:23: UnboundLocalError\nE UnboundLocalError: cannot access local variable\n1 failed in 0.01s\n',{'tests':1,'passed':0,'failed':1},False),
        ('ordinary_missing_actor_report','collected 1 item\nassert Path("/app/report.json").exists()\nE AssertionError: missing actor report\n1 failed in 0.01s\n',None,True),
        ('ordinary_missing_actor_file','collected 1 item\nE FileNotFoundError: [Errno 2] No such file: /app/output.csv\n1 failed in 0.01s\n',None,True),
        ('standalone_official_summary','Executed tests: 4\n2 passed, 2 failed; completed\n',None,True)]
    with tempfile.TemporaryDirectory(prefix='paired-verifier-evidence-') as temporary:
        for name,text,ctrf,expected in cases:
            directory=Path(temporary)/name;directory.mkdir()
            collection,canary=pair(directory)
            if text is not None:evidence(directory,text,ctrf)
            report=head_pair_validity(collection,directory,canary)
            assert report['valid'] is expected,(name,report)
            assert report['labels']==[0.,1.]
            rows.append(dict(case=name,valid=report['valid'],expected=expected,official_execution=report['official_execution'],raw_rewards_preserved=report['labels']))
    real=ROOT/'artifacts/paired_guide_collection_20261011/distribution-search-pair-mechanism-retry1-20261011'
    retry={name:official_verifier_evidence(base) for name,base in (('primary',real),('secondary',real/'secondary'))}
    assert all(v['valid'] and v['completed_tests']==4 for v in retry.values())
    known=ROOT/'jobs/skillsbench-v83-memory-mh-earthquake-phase-association-remote152-20261011-archive-transport-refill1/earthquake-phase-association__hrx8fWh'
    actual_fault=official_verifier_evidence(known)
    assert actual_fault['valid'] is False
    output=dict(passed=True,model_calls=0,VM_calls=0,synthetic_native_shaped_gate_cases=rows,
        actual_retry1_official_readback=retry,actual_known_verifier_runtime_fault=actual_fault,
        original_reward_and_cost_files_modified=False,
        no_TB89_fit_allowed=True,no_current_policy_certificate=True)
    path=ROOT/'artifacts/paired_label_validity_offline_probe_20261011.json';path.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(passed=True,report=str(path),cases=[{'case':r['case'],'valid':r['valid']} for r in rows],retry1_both_completed_tests=4,actual_verifier_fault_valid=actual_fault['valid'])))

if __name__=='__main__':main()
