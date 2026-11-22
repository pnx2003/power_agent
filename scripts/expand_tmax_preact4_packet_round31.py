"""Once bounded SECOND range packet; reuse old compressed prefixes, metadata-only split."""
import argparse,collections,io,json,math,os,pathlib,random,re,time,urllib.request
from scripts.expand_tmax_verified_rollouts_round30 import FRAGMENTS,LIMIT,PROXIES,ZstdReader,stream_tar_json_rows,now,write
from scripts.read_tmax_verified_public_prefixes import TOKENIZER,label_gate
from scripts.verified_RL_pairwise_core_round30 import public_instruction
from scripts.tmax_preact4_public_reader_round31 import preaction4
OLD=pathlib.Path('/cpfs01/pnx/power_agent/artifacts/tmax_verified_rollout_expansion_round30_20261012')
BENCHMARK=pathlib.Path('/cpfs01/pnx/terminal-bench-2-1/tasks')

def transfer_one(fragment,folder,receipt):
    url=f'https://huggingface.co/allenai/tmax-9b/resolve/main/rollouts/archives/{fragment}/rollouts/rollouts.tar.zst.part-000'
    receipt.update(url=url,new_range=f'bytes={LIMIT}-{2*LIMIT-1}',new_bytes=0,new_download_started_utc=now())
    request=urllib.request.Request(url,headers={'Range':receipt['new_range']})
    with urllib.request.urlopen(request,timeout=180) as response:
        content_range=response.headers.get('Content-Range','');receipt.update(http_status=response.status,content_range=content_range)
        match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+|\*)',content_range)
        if response.status!=206 or match is None or int(match[1])!=LIMIT or int(match[2])>=2*LIMIT:raise RuntimeError('Exact second bounded byte range not honored; refuse fallback')
        with (folder/'rollouts.second_range.zst').open('xb') as fp:
            while receipt['new_bytes']<LIMIT:
                chunk=response.read(min(1024*1024,LIMIT-receipt['new_bytes']))
                if not chunk:break
                fp.write(chunk);receipt['new_bytes']+=len(chunk)
        if receipt['new_bytes']!=int(match[2])-int(match[1])+1:raise RuntimeError('Second range transfer incomplete; no automatic retry')
        receipt['source_archive_total_bytes']=int(match[3]) if match[3]!='*'else None
    old=OLD/fragment/'rollouts.prefix.zst';assert old.stat().st_size==LIMIT
    with (folder/'rollouts.prefix64.zst').open('xb') as target:
        for source in [old,folder/'rollouts.second_range.zst']:
            with source.open('rb') as fp:
                while True:
                    chunk=fp.read(1024*1024)
                    if not chunk:break
                    target.write(chunk)
    receipt.update(old_bytes_copied=LIMIT,combined_compressed_bytes=LIMIT+receipt['new_bytes'],new_download_finished_utc=now())

def process_one(fragment,folder,tokenizer,receipt):
    old_keys=set()
    for line in(OLD/fragment/'row_metadata.jsonl').open():
        x=json.loads(line);old_keys.add((x['member'],x['record_index']))
    z=ZstdReader(folder/'rollouts.prefix64.zst');stream=io.BufferedReader(z,1024*1024);counts=collections.Counter();tasks=set()
    with (folder/'raw_new_rollout_rows.jsonl').open('x')as rawfp,(folder/'public_preact4_new.jsonl').open('x')as pubfp,(folder/'row_metadata_new.jsonl').open('x')as metfp,(folder/'labels_new_separate.jsonl').open('x')as labfp:
        try:
            for member,index,row in stream_tar_json_rows(stream,receipt):
                if (member,index)in old_keys:counts['old_complete_rows_replayed_not_duplicated']+=1;continue
                ids=row.get('ground_truth')or[];ids=ids if isinstance(ids,list)else[str(ids)];identity=dict(fragment=fragment,member=member,record_index=index,task_ids=ids,step=row.get('step'),sample_idx=row.get('sample_idx'),prompt_idx=row.get('prompt_idx'))
                instruction,extraction=public_instruction(tokenizer.decode(row['prompt_tokens'],skip_special_tokens=False));parsed=preaction4(row['response_tokens'],tokenizer)
                public=dict(identity,instruction=instruction,earlier_public_turns=parsed['earlier_public_turns'],latest_action_raw=parsed['latest_action_raw'],available=parsed['available']and instruction is not None,
                            schema='K4_PREACTION_instruction_publicexchanges1to3_action4_no_feedback4',tool_semantics='Original teacher persistentbash/actual publicharness feedback',fourth_feedback_or_later_excluded=True)
                meta=dict(identity,normalized_public_instruction=' '.join((instruction or'').split()),instruction_extraction=extraction,public_feature_available=public['available'],
                          public_feature_unavailable_reason=parsed['unavailable_reason']if instruction is not None else'missing_public_instruction',
                          privileged_grader_at_prior_exchange=parsed['privileged_grader_at_prior_exchange'],completed_prior_public_exchanges=len(parsed['earlier_public_turns']),
                          preaction4_response_token_end_exclusive=parsed['preaction4_response_token_end_exclusive'],fourth_feedback_or_later_tokens_decoded=False,
                          exact_actor_tokens_used=None,exact_remaining_tokens=None,exact_time_remaining_seconds=None,original_full_response_mask_available=False,
                          response_token_count=len(row.get('response_tokens')or[]),logprob_count=len(row.get('logprobs')or[]),
                          zero_logprob_positions=sum(v==0 for v in(row.get('logprobs')or[])),fit_allowed=False)
                # Public/meta complete for this row before separate official-outcome audit.
                rawfp.write(json.dumps(row,ensure_ascii=False)+'\n');pubfp.write(json.dumps(public,ensure_ascii=False)+'\n');metfp.write(json.dumps(meta,ensure_ascii=False)+'\n')
                label=label_gate(row);label.update(identity);labfp.write(json.dumps(label)+'\n')
                counts['new_complete_rows']+=1;counts['preaction4_available']+=public['available'];tasks.update(ids)
                # No reward/outcome counts in progress; future validation universe not allocated yet.
                if counts['new_complete_rows']%100==0:
                    receipt['counts']=dict(counts);write(folder/'receipt.json',receipt);print(json.dumps(dict(event='new_public_rows',fragment=fragment,counts=dict(counts))),flush=True)
        except Exception as error:receipt.update(process_error_type=type(error).__name__,process_error=str(error))
        finally:receipt.update(counts=dict(counts),new_task_ids=sorted(tasks),combined_decompressed_bytes=z.expanded_bytes);stream.close()

def prepare_old_dev_features(out,tokenizer):
    counts=collections.Counter()
    with(out/'old_dev_public_preact4.jsonl').open('x')as pubfp,(out/'old_dev_preact4_metadata.jsonl').open('x')as metfp:
        for fragment in FRAGMENTS:
            meta=[json.loads(line)for line in(OLD/fragment/'row_metadata.jsonl').open()]
            with(OLD/fragment/'raw_rollout_rows.jsonl').open()as fp:
                for i,line in enumerate(fp):
                    row=json.loads(line);m=meta[i];identity={key:m[key]for key in ['fragment','member','record_index','task_ids','step','sample_idx','prompt_idx']}
                    instruction,extraction=public_instruction(tokenizer.decode(row['prompt_tokens'],skip_special_tokens=False));parsed=preaction4(row['response_tokens'],tokenizer)
                    public=dict(identity,instruction=instruction,earlier_public_turns=parsed['earlier_public_turns'],latest_action_raw=parsed['latest_action_raw'],available=parsed['available']and instruction is not None,
                                schema='K4_PREACTION_instruction_publicexchanges1to3_action4_no_feedback4',old_dev_source_reference=str(OLD/fragment),fourth_feedback_or_later_excluded=True)
                    metadata=dict(identity,available=public['available'],unavailable_reason=parsed['unavailable_reason'],normalized_public_instruction=' '.join((instruction or'').split()),
                                  old_dev_only_train_never_new_validation=True,final_split_mapping_path=str(out/'split_metadata.json'),label_source_reference=str(OLD/fragment/'labels_separate.jsonl'),
                                  preaction4_response_token_end_exclusive=parsed['preaction4_response_token_end_exclusive'],exact_actor_tokens_used=None,exact_remaining_tokens=None,exact_time_remaining_seconds=None)
                    pubfp.write(json.dumps(public,ensure_ascii=False)+'\n');metfp.write(json.dumps(metadata)+'\n');counts['rows']+=1;counts['preaction4_available']+=public['available']
    return dict(counts)

def allocate_metadata_split(out,registration):
    parent={};owner={};dev=set();reasons=collections.defaultdict(set);rowcounts=collections.Counter();instructions=collections.defaultdict(set)
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):
        aa,bb=find(a),find(b)
        if aa!=bb:parent[max(aa,bb)]=min(aa,bb)
    quarantine=registration['quarantine'];banned=set(quarantine['current_cohort_and_next8_task_ids']);suffixes=set(quarantine['known_suffix_aliases'])
    known=[(x['task'],x.get('normalized_text',x.get('normalized_instruction','')))for x in quarantine['known_public_instructions']]
    benchmark=[(p.parent.name,' '.join(p.read_text().split()))for p in BENCHMARK.glob('*/instruction.md')]
    for source,kind,filename in [(OLD,'old_dev','row_metadata.jsonl'),(out,'new_packet','row_metadata_new.jsonl')]:
        for fragment in FRAGMENTS:
            path=source/fragment/filename
            if not path.exists():continue
            with path.open()as fp:
                for line in fp:
                    row=json.loads(line);ids=row['task_ids'];text=row['normalized_public_instruction']
                    for task in ids:
                        find(task);rowcounts[(kind,task)]+=1
                        if kind=='old_dev':dev.add(task)
                        if task in banned or task.rsplit('_',1)[-1]in suffixes:reasons[task].add('current24_ID_or_suffix_quarantine')
                        for name,s in known+benchmark:
                            if text and s and(text==s or s in text or text in s):reasons[task].add('current24_or_benchmark_instruction_overlap:'+name)
                        if text:
                            instructions[task].add(text)
                            if text in owner:union(task,owner[text])
                            else:owner[text]=task
                    for task in ids[1:]:union(ids[0],task)
    groups=collections.defaultdict(list)
    for task in parent:groups[find(task)].append(task)
    greasons={g:sorted(set().union(*(reasons[t]for t in ts)))for g,ts in groups.items()};gdev={g:bool(set(ts)&dev)for g,ts in groups.items()}
    unknown=sorted(g for g in groups if not greasons[g]and not gdev[g]);random.Random(registration['split_rule']['master_seed']).shuffle(unknown);validation=set(unknown[:math.ceil(len(unknown)/5)])
    mapping={task:dict(canonical_group=g,split='quarantine'if greasons[g]else'validation'if g in validation else'train',quarantine_reasons=greasons[g],contains_old_R30_dev_alias=gdev[g],old_rows=rowcounts[('old_dev',task)],new_rows=rowcounts[('new_packet',task)])for g,ts in groups.items()for task in ts}
    result=dict(saved_utc=now(),task_mapping=mapping,canonical_groups={g:sorted(ts)for g,ts in groups.items()},master_seed=registration['split_rule']['master_seed'],
                canonical_unknown_groups=len(unknown),new_validation_groups=len(validation),new_training_unknown_groups=len(unknown)-len(validation),old_dev_groups=sum(gdev[g]and not greasons[g]for g in groups),quarantine_groups=sum(bool(x)for x in greasons.values()),benchmark_instruction_count=len(benchmark),
                split_labels_read=False,units_selected_before_outcome_or_contrast_filter=True,no_old_dev_alias_in_validation=all(not gdev[g]for g in validation),
                computed_from='Only old/new metadata IDs and normalized publicinstructions; no label files opened')
    write(out/'split_metadata.json',result);return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--registration',type=pathlib.Path,required=True);args=ap.parse_args()
    for name in PROXIES:os.environ.pop(name,None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');out=args.output;out.mkdir(parents=True,exist_ok=True)
    if(out/'protocol.json').exists():raise RuntimeError('Once packet already frozen; no replay')
    registration=json.loads(args.registration.read_text());assert registration['split_rule']['master_seed']==2026103101
    protocol=dict(created_utc=now(),stage='frozen_before_new_range',registration=registration,registration_path=str(args.registration),old_dev_source=str(OLD),fragment_list=FRAGMENTS,
                  new_range=f'bytes={LIMIT}-{2*LIMIT-1}',new_per_fragment_byte_cap=LIMIT,total_new_byte_cap=6*LIMIT,old_prefix_reused_not_redownloaded=True,automatic_retry=False,
                  public_schema='instruction + earlier3 public assistant/tool exchanges + complete action4 BEFOREexecution; feedback4 never read or required',
                  token_stream_spans='Actor+environment/formatting positions, not actorusage/remaining budget',label_scope='Historical verified-completion conditional outcome; unknownreturns remainnull',
                  model_GPU_encoder_fit_actor_VM_calls=0,old_source_mutated=False)
    write(out/'protocol.json',protocol);write(out/'launch_status.json',dict(pid=os.getpid(),stage='CPU_tokenizer_loading',utc=now()))
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(TOKENIZER,local_files_only=True);receipts=[]
    write(out/'launch_status.json',dict(pid=os.getpid(),stage='CPU_old_dev_preact4_features_no_label_reads',utc=now()))
    old_dev_features=prepare_old_dev_features(out,tokenizer)
    for fragment in FRAGMENTS:
        folder=out/fragment;folder.mkdir();receipt=dict(fragment=fragment,started_utc=now(),automatic_retry=False)
        write(out/'launch_status.json',dict(pid=os.getpid(),stage='second_range_download',fragment=fragment,utc=now()))
        try:
            transfer_one(fragment,folder,receipt);write(out/'launch_status.json',dict(pid=os.getpid(),stage='CPU_oldprefix_plus_newrange_stream',fragment=fragment,utc=now()));process_one(fragment,folder,tokenizer,receipt)
        except Exception as error:receipt.update(error_type=type(error).__name__,error=str(error))
        receipt['ended_utc']=now();write(folder/'receipt.json',receipt);receipts.append(receipt);print(json.dumps(dict(event='fragment_complete',fragment=fragment,counts=receipt.get('counts'),error=receipt.get('error')or receipt.get('process_error'))),flush=True)
    split=allocate_metadata_split(out,registration)
    totals=collections.Counter()
    for r in receipts:totals.update(r.get('counts')or{})
    summary=dict(ended_utc=now(),pid=os.getpid(),fragment_receipts=receipts,actual_new_download_bytes=sum(r.get('new_bytes',0)for r in receipts),totals=dict(totals),all_task_ids=len(split['task_mapping']),
                 old_dev_features=old_dev_features,split_counts={k:split[k]for k in ['canonical_unknown_groups','new_validation_groups','new_training_unknown_groups','old_dev_groups','quarantine_groups']},split_metadata_saved_before_outcome_readback=True,labels_not_used_for_split=True,model_GPU_encoder_fit_actor_VM_calls=0,old_R30_source_unchanged=True)
    write(out/'summary.json',summary);write(out/'launch_status.json',dict(pid=os.getpid(),stage='terminal',utc=now()));print(json.dumps(dict(event='packet_terminal',totals=dict(totals),split_counts=summary['split_counts'])),flush=True)
if __name__=='__main__':main()
