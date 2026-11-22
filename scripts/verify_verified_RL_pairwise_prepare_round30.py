"""One meaningful CPU loss/group/public-renderer check; no model or fit."""
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

from scripts.verified_RL_pairwise_core_round30 import (
    objective, contrast_groups, group_metrics, whole_task_bootstrap, teacher_sections)
from scripts.tmax_K1_source_public_renderer import input_ids

ROOT=Path('/cpfs01/pnx/power_agent')


def main():
    rows=[dict(task=t,fragment=f,step=s,split=split,canonical_group=alias)
          for t,f,s,split,alias in [
            ('a','f0',0,'train','aliasab'),('a','f0',0,'train','aliasab'),
            ('a','f0',0,'train','aliasab'),('b','f0',0,'train','aliasab'),
            ('b','f0',0,'train','aliasab'),('c','f1',0,'validation','c'),
            ('c','f1',0,'validation','c'),('c','f1',1,'validation','c'),
            ('d','f1',0,'validation','d')]]
    labels=np.array([1,1,0,1,0,1,0,1,-1])
    vectors=np.array([[1.,0.,.1],[.7,.3,.2],[0.,1.,-.1],
        [1.,1.,-.2],[-1.,0.,.4],[.2,.4,.1],[.6,-.3,.2],[0.,1.,0.],[1.,0.,0.]])
    train=contrast_groups(rows,labels,'train');valid=contrast_groups(rows,labels,'validation')
    assert len(train)==2 and all(g['contrast']for g in train)
    assert len(valid)==3 and sum(g['contrast']for g in valid)==1
    # Alias ab is one split cluster, but a/b must never mix their pair environments.
    theta=np.array([.11,-.17,.07])
    loss,gradient=objective(theta,vectors,train)
    explicit=.01/2*float(theta@theta);explicit_gradient=.01*theta.copy()
    for group in train:
        diffs=np.array([vectors[p]-vectors[n]for p in group['positive']for n in group['negative']])
        margins=diffs@theta
        explicit+=float(np.logaddexp(0.,-margins).mean())/2
        explicit_gradient+=(-diffs/(1+np.exp(margins))[:,None]).mean(axis=0)/2
    assert np.allclose(loss,explicit) and np.allclose(gradient,explicit_gradient)
    direction=np.array([.3,-.7,.5]);direction/=np.linalg.norm(direction);epsilon=1e-6
    numeric=(objective(theta+epsilon*direction,vectors,train)[0]-objective(theta-epsilon*direction,vectors,train)[0])/(2*epsilon)
    error=abs(numeric-gradient@direction)
    assert error<1e-8
    metrics=group_metrics(vectors@theta,valid)
    assert metrics[0]['pair_AUC']in(0.,.5,1.) and metrics[1]['pair_AUC']is None and metrics[2]['pair_AUC']is None
    boot=whole_task_bootstrap(metrics,{'c','d'})
    assert boot['requested_draws']==2000 and boot['undefined_no_contrast_draws']>0
    # Actual public tokenized constructor; only CPU local tokenizer, no neural encoder.
    expansion=ROOT/'artifacts/tmax_verified_rollout_expansion_round30_20261012'
    split=json.loads((expansion/'split_metadata.json').read_text())
    plan=json.loads((expansion/'protocol.json').read_text())
    actual=None
    for fragment in plan['fragment_list']:
        for public in map(json.loads,(expansion/fragment/'public_causal_prefixes.jsonl').open()):
            tasks=public.get('task_ids')or[]
            if len(tasks)!=1 or split['task_mapping'][tasks[0]]['split']=='quarantine':continue
            actual=public;break
        if actual:break
    sections,extraction=teacher_sections(actual)
    canonical=json.loads(sections['initial_head']);feedback=json.loads(sections['first_action_feedback'])[0]
    assert canonical['tool_calls'][0]['name']=='bash'
    assert '<tool_call>'in canonical['content']
    assert feedback['feedback_role']=='teacher_persistent_bash_output'
    assert '<tool_response>'not in feedback['content']
    changed=dict(actual,terminal_stdout='FUTURE VERIFIER',label=1,raw_reward=1,step=999,
        task_ids=['future_id_does_not_enter_input'])
    assert teacher_sections(changed)[0]==sections
    import os
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained('/cpfs01/models/Qwen/Qwen3-Embedding-4B',local_files_only=True)
    ids,statistics=input_ids(tokenizer,sections,dict(instruction=2048,initial_head=4096,first_action_feedback=2048),8192)
    assert len(ids)<=8192
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,
        actor_API_VM_GPU_encoder_fit_calls=0,CPU_local_tokenizer_only=True,
        explicit_all_pairs_matches_chunked_loss_and_gradient=True,
        directional_gradient_error=float(error),equal_contrast_group_weight_fixture_pairs=[2,1],
        split_alias_not_pair_environment=True,validation_objective_rows=0,
        single_label_and_NULL_AUC_undefined=True,whole_task_bootstrap_fixture=boot,
        actual_public_constructor=dict(fragment=actual['fragment'],member=actual['member'],record_index=actual['record_index'],
            extraction=extraction,original_bash_semantics_preserved=True,
            raw_XML_retained_in_content=True,tool_wrapper_removed_without_rewriting_output=True,
            future_label_ID_phase_fields_cannot_enter_sections=True,encoder_input_tokens=len(ids),truncation=statistics),
        source_fit_or_deployment=False)
    path=ROOT/'artifacts/verified_RL_pairwise_offline_preparation_review_round30_20261012.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(path),passed=True,gradient_error=error,actual_constructor_tokens=len(ids))))


if __name__=='__main__':main()
