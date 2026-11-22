"""Read completed expansion, audit immutable joins/privilege/resource strata without fitting."""
import argparse,collections,json,pathlib
from scripts.expand_tmax_verified_rollouts_round30 import FRAGMENTS,SEEN,LIMIT

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,required=True);args=ap.parse_args();base=args.output
    summary=json.loads((base/'summary.json').read_text());split=json.loads((base/'split_metadata.json').read_text());counts=collections.Counter();phase=collections.defaultdict(collections.Counter);errors=[];instructions=collections.Counter();perfrag=[]
    markers={'grader':'Test execution complete.','reward_line':'Reward:','official_test_path':'/tests/test.sh','reward_file_path':'reward.txt','submit':'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}
    def key(x):return (x['fragment'],x['member'],x['record_index'])
    for frag in FRAGMENTS:
        folder=base/frag;receipt=json.loads((folder/'receipt.json').read_text());local=collections.Counter()
        with (folder/'public_causal_prefixes.jsonl').open() as pf,(folder/'row_metadata.jsonl').open() as mf,(folder/'labels_separate.jsonl').open() as lf:
            sentinel=object()
            while True:
                lines=[next(fp,sentinel) for fp in (pf,mf,lf)]
                if all(x is sentinel for x in lines):break
                if any(x is sentinel for x in lines):errors.append({'fragment':frag,'reason':'row_file_lengths_differ'});break
                public,meta,label=map(json.loads,lines);counts['rows']+=1;local['rows']+=1
                if not key(public)==key(meta)==key(label):errors.append({'fragment':frag,'reason':'identity_join_mismatch'})
                instructions[meta['instruction_extraction']]+=1
                for task in meta['task_ids']:
                    allocation=split['task_mapping'].get(task)
                    if allocation is None:errors.append({'task':task,'reason':'missing_split_task'});continue
                    counts['rows_'+allocation['split']]+=1
                    if task in SEEN and allocation['split']!='quarantine':errors.append({'task':task,'reason':'R29_task_not_quarantined'})
                    group=(allocation['canonical_group'],frag,meta['step'])
                    phase[group]['rows']+=1
                    if label['label'] is not None:phase[group]['positive' if label['label']==1 else 'negative']+=1
                counts['first_reward_nonzero']+=meta['first_recorded_step_reward']not in (None,0)
                counts['final_step_count_equals_one']+=meta['final_recorded_step_count']==1
                counts['first_grader_suppressed']+=meta['first_official_feedback_suppressed']
                counts['exact_resource_fields_present']+=meta['exact_remaining_token_budget'] is not None or meta['exact_remaining_wall_time'] is not None
                counts['first_feedback_available']+=bool(public['first_tool_feedback_raw'])
                counts['response_logprob_lengths_match']+=meta['response_token_count']==meta['logprob_count']
                counts['response_token_positions']+=meta['response_token_count'];counts['zero_logprob_positions']+=meta['zero_logprobs']
                for name,marker in markers.items():
                    counts['head_'+name]+=marker in public['first_assistant_raw'];counts['feedback_'+name]+=marker in public['first_tool_feedback_raw']
        perfrag.append({'fragment':frag,'rows':local['rows'],'compressed_bytes':receipt.get('bytes_read'),'parse_stop':receipt.get('parse_stop'),'last_partial_line':receipt.get('last_partial_line'),'decompressed_bytes':receipt.get('decompressed_bytes'),'automatic_retry':receipt.get('automatic_retry')})
    assert counts['rows']==summary['totals']['rows'];assert sum(x['compressed_bytes']or 0 for x in perfrag)<=len(FRAGMENTS)*LIMIT
    report={'metadata_audit_passed':not errors,'errors':errors,'counts':dict(counts),'instruction_extraction':dict(instructions),'fragments':perfrag,
            'task_phase_group_counts':len(phase),'task_phase_contrast_group_counts':sum(v['positive']>0 and v['negative']>0 for v in phase.values()),
            'split_group_counts':{k:split[k]for k in ['eligible_group_count','train_group_count','validation_group_count','quarantined_group_count']},
            'privilege_caveat':'Only final done exists, not individual first-step done. Actual markers/nonzero first reward audited; do not infer hidden-grader permission from first feedback causality.',
            'public_feedback_law':'Original literal persistent bash. Official feedback suppressed; no postfirst replies/terminal label text in critic publicfeatures.',
            'resources_and_probability':'Exact initial/remaining caps,time,temperature,checkpoint/tokenizer revision,full model-token mask unavailable. Historical processed behavior likelihoods retain raw alignment, zero environmental placeholders are not actor probabilities.',
            'label_scope':'E_teacher[Y | publicprefix,task,S=verifiedcompleted]; nonterminal raw0 and other unverified rows retainednull, selection depends on head+continuation',
            'population_scope':'Six fixed compressed beginnings, not representative corpus; no outcome-based byte range selection; no retries',
            'current_Q_or_importance_sampling_or_deployment_claim':False,'model_gpu_encoder_fit_actor_vm_calls':0}
    (base/'metadata_prefix_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
