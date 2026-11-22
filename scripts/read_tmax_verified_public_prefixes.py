"""Causal public prefix extraction and separate conservative outcome audit; CPU/tokenizer only."""
import json,re,pathlib,collections,os
TOKENIZER='/cpfs01/models/Qwen/Qwen3.5-9B'
def label_gate(row):
 req=row.get('request_info')or{};state=req.get('rollout_state')or{};raw=row.get('reward');output=state.get('tool_output')or''
 tail=output.rsplit('Test execution complete.',1)[-1] if 'Test execution complete.' in output else ''
 n=re.search(r'collected (\d+) items?',tail);passed=re.search(r'(\d+) passed',tail);failed=re.search(r'(\d+) failed',tail);errors=re.search(r'(\d+) errors?',tail)
 rewarded=re.findall(r'Reward: ([0-9.]+)',tail);parsed=float(rewarded[-1]) if rewarded else None
 reasons=[]
 if state.get('done') is not True:reasons.append('environment_not_terminal')
 if req.get('timeouts') or state.get('timeout'):reasons.append('timeout')
 if req.get('tool_errors') or state.get('tool_error'):reasons.append('harness_tool_error')
 if not tail:reasons.append('no_official_terminal_test_message')
 if not n or int(n[1])<=0:reasons.append('no_positive_pytest_collection_evidence')
 if errors and int(errors[1])>0:reasons.append('pytest_errors_need_individual_audit')
 if raw not in (0.,1.):reasons.append('binary_outcome_not_available')
 if parsed!=raw:reasons.append('terminal_reward_mismatch')
 if raw==1. and not passed:reasons.append('no_pass_summary')
 if raw==0. and not failed:reasons.append('no_executed_failure_summary')
 return {'valid_for_verified_binary_auxiliary':not reasons,'raw_reward':raw,'label':int(raw) if not reasons else None,'reasons':reasons,'terminal_done':state.get('done'),'collected':int(n[1]) if n else None,'passed':int(passed[1]) if passed else 0,'failed':int(failed[1]) if failed else 0,'terminal_stdout':tail,'reward_file_presence_recorded':False,'scope':'teacher_run_terminal_outcome_not_current_Q'}
def public_prefix(row,tokenizer):
 prompt=tokenizer.decode(row['prompt_tokens'],skip_special_tokens=False);text=tokenizer.decode(row['response_tokens'],skip_special_tokens=False)
 # First response begins inside assistant (prompt has already opened its role).
 end=text.find('<|im_end|>');head=text[:end] if end>=0 else text
 rest=text[end+len('<|im_end|>'):] if end>=0 else '';feedback='';reason=None
 if rest.startswith('<|im_start|>user\n<tool_response>'):
  stop=rest.find('<|im_end|>');feedback=rest[:stop+len('<|im_end|>')] if stop>=0 else '';reason=None if feedback else 'incomplete_first_tool_message'
 else:reason='no_causally_adjacent_first_tool_response'
 if 'Test execution complete.' in feedback and 'Reward:' in feedback:
  feedback='';reason='first_tool_response_is_official_grading_not_public_prefix'
 # Never use cumulative request_info.tool_outputs as features: it contains all future tools + verifier.
 return {'task_ids':row.get('ground_truth'),'prompt_idx':row.get('prompt_idx'),'step':row.get('step'),'sample_idx':row.get('sample_idx'),'public_prompt':prompt,'first_assistant_raw':head,'first_tool_feedback_raw':feedback,'feedback_missing_reason':reason,'tool_semantics':'original persistent bash; no renamed tmux semantics','local_tokenizer_path':TOKENIZER,'local_decode_reencode_token_ids_equal':tokenizer.encode(prompt,add_special_tokens=False)==row['prompt_tokens'],'original_tokenizer_byte_parity_verified':False,'exact_remaining_tokens':None,'exact_remaining_wall_time':None,'neural_model_calls':0}
def main():
 os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
 from transformers import AutoTokenizer
 t=AutoTokenizer.from_pretrained(TOKENIZER,local_files_only=True)
 base=pathlib.Path('artifacts/verified_public_rollout_audit_round29_20261012');sources=[base/'rollouts_first_rows.json',base/'rollouts_later_fragment_first_rows.json']+sorted((base/'fixed_additional_fragments').glob('*/rollouts_first_rows.json'))
 public=[];labels=[]
 for source in sources:
  if not source.exists():continue
  rows=json.loads(source.read_text())
  # Complete public rendering first; outcome join happens afterwards and is never part of features.
  features=[public_prefix(r,t) for r in rows]
  for i,x in enumerate(features):x['source_file']=str(source);x['record_index']=i;public.append(x)
  for i,r in enumerate(rows):x=label_gate(r);x.update(source_file=str(source),record_index=i,task_ids=r.get('ground_truth'),step=r.get('step'),sample_idx=r.get('sample_idx'));labels.append(x)
 (base/'verified_source_public_prefixes.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in public));(base/'verified_source_labels_separate.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in labels))
 valid=[x for x in labels if x['valid_for_verified_binary_auxiliary']];g=collections.defaultdict(list)
 for x in valid:g[tuple(x['task_ids']or[])].append(x['label'])
 report={'rows':len(labels),'valid_binary_rows':len(valid),'positive':sum(x['label'] for x in valid),'negative':sum(1-x['label'] for x in valid),'valid_task_groups':len(g),'mixed_task_groups':sum(any(v) and not all(v) for v in g.values()),'prefix_tool_feedback_available':sum(bool(x['first_tool_feedback_raw']) for x in public),'prompt_local_token_id_roundtrip_passed':sum(x['local_decode_reencode_token_ids_equal'] for x in public),'exact_resource_fields_available':False,'corpus_representative':False,'fit_or_actor_launched':False,'reasons':dict(collections.Counter(y for x in labels for y in x['reasons']))}
 (base/'verified_source_prefix_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
