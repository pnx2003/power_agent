"""Once-only fixed bounded TMax archive expansion, CPU streaming and no fit/model calls."""
import argparse,collections,ctypes,ctypes.util,datetime,io,json,math,os,pathlib,random,re,tarfile,time,urllib.request
from scripts.read_tmax_verified_public_prefixes import TOKENIZER,label_gate,public_prefix
FRAGMENTS=[f'swerl_qwen35_9b_fp32lm_dppo_g32__42__{x}' for x in ['1779647982','1779685677','1779689077','1779775702','1779806883','1779819805']]
LIMIT=32*1024*1024
OLD=pathlib.Path('artifacts/verified_public_rollout_audit_round29_20261012')
SEEN=['task_005558_3f18b608','task_003858_854ccdb8','task_007432_ee6e68bb','task_006570_51160e63','task_005165_49338f46']
PROXIES=('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
class Buffer(ctypes.Structure):_fields_=[('src',ctypes.c_void_p),('size',ctypes.c_size_t),('pos',ctypes.c_size_t)]
class ZstdReader(io.RawIOBase):
    """Decompress bounded stored prefix without accumulating expanded archive in memory."""
    def __init__(self,path):
        super().__init__();self.fp=open(path,'rb');self.lib=ctypes.CDLL(ctypes.util.find_library('zstd'))
        self.lib.ZSTD_createDStream.restype=ctypes.c_void_p
        self.lib.ZSTD_initDStream.argtypes=[ctypes.c_void_p]
        self.lib.ZSTD_decompressStream.argtypes=[ctypes.c_void_p,ctypes.POINTER(Buffer),ctypes.POINTER(Buffer)]
        self.lib.ZSTD_decompressStream.restype=ctypes.c_size_t
        self.lib.ZSTD_isError.argtypes=[ctypes.c_size_t]
        self.lib.ZSTD_freeDStream.argtypes=[ctypes.c_void_p]
        self.ctx=self.lib.ZSTD_createDStream();self.lib.ZSTD_initDStream(self.ctx)
        self.ib=Buffer(None,0,0);self.source=None;self.input_eof=False;self.expanded_bytes=0;self.last_ret=None
    def readable(self):return True
    def readinto(self,target):
        while True:
            if self.ib.pos>=self.ib.size:
                chunk=self.fp.read(512*1024)
                if chunk:self.source=ctypes.create_string_buffer(chunk);self.ib=Buffer(ctypes.cast(self.source,ctypes.c_void_p),len(chunk),0)
                else:self.input_eof=True
            if self.input_eof:return 0
            buf=(ctypes.c_char*len(target)).from_buffer(target);ob=Buffer(ctypes.cast(buf,ctypes.c_void_p),len(target),0)
            previous=self.ib.pos;ret=self.lib.ZSTD_decompressStream(self.ctx,ctypes.byref(ob),ctypes.byref(self.ib));self.last_ret=ret
            if self.lib.ZSTD_isError(ret):raise OSError('zstd stream error')
            self.expanded_bytes+=ob.pos
            if ob.pos:return ob.pos
            if self.ib.pos==previous:raise OSError('zstd stream made no progress')
    def close(self):
        if not self.closed:self.fp.close();self.lib.ZSTD_freeDStream(self.ctx)
        super().close()
def exclusions():
    a=json.loads(pathlib.Path('artifacts/paired_training_cohort16_protocol_20261011.json').read_text())
    b=json.loads(pathlib.Path('artifacts/tmax_independent_next8_source_round27_20261012.json').read_text())
    paths=[pathlib.Path(x['task_path'])/'instruction.md' for x in a['rows']]+[pathlib.Path(x) for x in b['public_instruction_paths']]
    return [{'task':p.parent.name,'instruction_path':str(p),'normalized_instruction':' '.join(p.read_text().split())} for p in paths]
def frozen_plan(out,split):
    return {'created_utc':now(),'stage':'frozen_before_download','fragment_list':FRAGMENTS,
            'per_fragment_compressed_byte_limit':LIMIT,'total_rollout_byte_limit':6*LIMIT,
            'range':'bytes=0-33554431','selection':'Original six chronological nonempty R29 fragments; not based on labels; no retries',
            'metadata':'Reuse existing sanitized R29 metadata; no extra metadata/logprob downloads',
            'original_seen_task_ids_not_new_validation':SEEN,'excluded_public_task_instructions':exclusions(),
            'split_registration_path':str(split),'split_registration':json.loads(split.read_text()),
            'benchmark_instruction_inventory_path':'/cpfs01/pnx/terminal-bench-2-1/tasks',
            'public_instruction_extraction':'First actual user role, remove exact Please solve this task prefix and exact common bash-workflow suffix if present; otherwise retain complete user text with uncertainty',
            'unverified_zero_law':'Retain rawreturn0 separately with verifiedlabel null; not an official failed test',
            'public_feature_law':'Recorded publicprompt + first complete raw assistant head + immediately corresponding publicfeedback; no later tools/official grader',
            'behavior_probability_law':'Historical processed logprobs; environment tokens masked0 with zero placeholders; per-row original full mask not recorded, no target IS claim',
            'source_scope':'Historical Qwen3.5-9B RL phases, exact initial resources/temperature/tokenizer revision unknown; verified-completion conditional supervision only',
            'model_gpu_encoder_fit_actor_vm_calls':0,'six_proxy_variables_unset':True,'old_round29_mutated':False}
def download(frag,path,receipt):
    url=f'https://huggingface.co/allenai/tmax-9b/resolve/main/rollouts/archives/{frag}/rollouts/rollouts.tar.zst.part-000'
    receipt.update(url=url,download_started_utc=now(),maximum_bytes=LIMIT,bytes_read=0)
    request=urllib.request.Request(url,headers={'Range':f'bytes=0-{LIMIT-1}'})
    with urllib.request.urlopen(request,timeout=180) as response:
        receipt.update(http_status=response.status,content_range=response.headers.get('Content-Range'))
        if response.status!=206:raise RuntimeError('Byte range not honored; refuse full archive')
        with path.open('xb') as fp:
            while receipt['bytes_read']<LIMIT:
                chunk=response.read(min(1024*1024,LIMIT-receipt['bytes_read']))
                if not chunk:break
                fp.write(chunk);receipt['bytes_read']+=len(chunk)
    receipt['download_ended_utc']=now()
def inherited_metadata(frag):
    if frag.endswith('1779647982'):p=OLD/'metadata_first_rows.json'
    elif frag.endswith('1779685677'):p=OLD/'metadata_later_fragment_first_rows.json'
    else:p=OLD/'fixed_additional_fragments'/frag/'metadata_first_rows.json'
    return {'source_path':str(p),'sanitized_metadata':json.loads(p.read_text()) if p.exists() else None}
def stream_tar_json_rows(stream,receipt):
    """Read tar headers/member bytes directly; truncated members retain complete lines."""
    next_name=None;members=[];receipt['members']=members
    while True:
        header=stream.read(512)
        if not header:return
        if len(header)!=512:receipt['parse_stop']='incomplete_tar_header';return
        if header==b'\0'*512:return
        info=tarfile.TarInfo.frombuf(header,'utf-8','surrogateescape')
        if next_name:info.name=next_name;next_name=None
        members.append({'name':info.name,'full_member_size':info.size,'type':info.type.decode('ascii','replace')})
        remaining=info.size;pending=b'';index=0;special=bytearray()
        while remaining:
            chunk=stream.read(min(65536,remaining))
            if not chunk:
                receipt.update(parse_stop='bounded_prefix_ended_inside_member',truncated_member=info.name,missing_member_bytes=remaining)
                break
            remaining-=len(chunk)
            if info.isfile():
                pending+=chunk;lines=pending.split(b'\n');pending=lines.pop()
                for line in lines:
                    if not line:continue
                    try:row=json.loads(line)
                    except (json.JSONDecodeError,UnicodeDecodeError) as error:
                        receipt['invalid_complete_lines']=receipt.get('invalid_complete_lines',0)+1
                        receipt.setdefault('first_invalid_line',{'member':info.name,'record_index':index,'error_type':type(error).__name__});index+=1;continue
                    if isinstance(row,dict):yield info.name,index,row
                    else:receipt['non_object_lines']=receipt.get('non_object_lines',0)+1
                    index+=1
            elif info.type in (tarfile.GNUTYPE_LONGNAME,tarfile.XHDTYPE,tarfile.XGLTYPE):special.extend(chunk)
        if info.isfile() and pending:
            try:row=json.loads(pending)
            except (json.JSONDecodeError,UnicodeDecodeError):receipt['last_partial_line']=dict(member=info.name,record_index=index,bytes=len(pending))
            else:
                if isinstance(row,dict):yield info.name,index,row
        if remaining:return
        if info.type==tarfile.GNUTYPE_LONGNAME:next_name=bytes(special).rstrip(b'\0').decode('utf-8','surrogateescape')
        elif info.type==tarfile.XHDTYPE:
            for record in bytes(special).splitlines():
                fields=record.split(b' ',1)
                if len(fields)==2 and fields[1].startswith(b'path='):next_name=fields[1][5:].decode('utf-8','surrogateescape')
        padding=(-info.size)%512
        if padding and len(stream.read(padding))!=padding:receipt['parse_stop']='incomplete_tar_padding';return

def process(frag,folder,tokenizer,excluded,receipt):
    stats=collections.Counter();tasks=collections.defaultdict(collections.Counter);rows=0
    z=ZstdReader(folder/'rollouts.prefix.zst');stream=io.BufferedReader(z,1024*1024)
    with (folder/'raw_rollout_rows.jsonl').open('x') as rawfp,(folder/'public_causal_prefixes.jsonl').open('x') as pubfp,(folder/'labels_separate.jsonl').open('x') as labfp,(folder/'row_metadata.jsonl').open('x') as metfp:
        try:
            for member,index,row in stream_tar_json_rows(stream,receipt):
                ids=row.get('ground_truth') or [];ids=ids if isinstance(ids,list) else [str(ids)]
                identity={'fragment':frag,'member':member,'record_index':index,'task_ids':ids,'step':row.get('step'),'sample_idx':row.get('sample_idx'),'prompt_idx':row.get('prompt_idx')}
                # Render public causal inputs before independent outcome join.
                public=public_prefix(row,tokenizer);public.update(identity)
                normalized=' '.join(public['public_prompt'].split())
                user=re.findall(r'<\|im_start\|>user\n(.*?)<\|im_end\|>',public['public_prompt'],re.S)
                instruction=user[0] if user else public['public_prompt'];instruction_extraction='first_user_message' if user else 'prompt_fallback'
                opening='Please solve this task:\n\n';ending='\n\nYou can execute bash commands and edit files'
                if instruction.startswith(opening) and ending in instruction:
                    instruction=instruction[len(opening):].split(ending,1)[0];instruction_extraction='exact_observed_teacher_wrapper_removed'
                normalized_instruction=' '.join(instruction.split())
                byid=sorted(set(ids)&set(excluded));bytext=[t for t,s in excluded.items() if s and s in normalized]
                state=(row.get('request_info')or{}).get('rollout_state')or{};rewards=state.get('rewards')or[]
                metadata=dict(identity,excluded_known_task_ids=byid,excluded_public_instruction_matches=bytext,
                              original_seen_task_any=bool(set(ids)&set(SEEN)),
                              normalized_public_instruction=normalized_instruction,instruction_extraction=instruction_extraction,
                              exact_remaining_token_budget=None,exact_remaining_wall_time=None,
                              response_token_count=len(row.get('response_tokens')or[]),logprob_count=len(row.get('logprobs')or[]),
                              zero_logprobs=sum(v==0 for v in (row.get('logprobs')or[])),
                              original_full_response_mask_available=False,fit_allowed=False,
                              first_recorded_step_reward=rewards[0] if rewards else None,
                              final_recorded_step_count=state.get('step_count'),
                              first_official_feedback_suppressed=public.get('feedback_missing_reason')=='first_tool_response_is_official_grading_not_public_prefix')
                label=label_gate(row);label.update(identity)
                rawfp.write(json.dumps(row,ensure_ascii=False)+'\n');pubfp.write(json.dumps(public,ensure_ascii=False)+'\n');labfp.write(json.dumps(label,ensure_ascii=False)+'\n');metfp.write(json.dumps(metadata,ensure_ascii=False)+'\n')
                rows+=1;stats['rows']+=1;stats['causal_feedback_available']+=bool(public['first_tool_feedback_raw']);stats['tokenizer_prompt_roundtrip_passed']+=public['local_decode_reencode_token_ids_equal']
                key='verified_positive' if label['label']==1 else 'verified_negative' if label['label']==0 else 'unverified'
                stats[key]+=1
                for task in ids:tasks[task][key]+=1;tasks[task]['rows']+=1
                if rows%100==0:
                    receipt.update(rows_complete=rows,stats=dict(stats),current_member=member);write(folder/'receipt.json',receipt)
                    print(json.dumps({'event':'rows_progress','fragment':frag,'rows':rows,'stats':dict(stats),'utc':now()}),flush=True)
        except Exception as error:receipt.update(parse_stop_type=type(error).__name__,parse_stop=str(error))
        finally:
            receipt.update(rows_complete=rows,stats=dict(stats),task_counts={k:dict(v) for k,v in tasks.items()},decompressed_bytes=z.expanded_bytes,zstd_last_return=z.last_ret)
            stream.close()
def save_metadata_only_split(out,plan):
    parent={};instruction_owner={};task_reasons=collections.defaultdict(set);task_rows=collections.Counter()
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):
        aa,bb=find(a),find(b)
        if aa!=bb:parent[max(aa,bb)]=min(aa,bb)
    registration=plan['split_registration'];quarantine=registration['quarantine']
    banned_ids=set(quarantine['current_cohort_and_next8_task_ids']+quarantine['already_seen_R29_teacher_task_ids'])
    banned_suffix=set(quarantine['known_suffix_aliases'])|{x.rsplit('_',1)[-1] for x in SEEN}
    benchmark=[(p.parent.name,' '.join(p.read_text().split())) for p in pathlib.Path(plan['benchmark_instruction_inventory_path']).glob('*/instruction.md')]
    for frag in FRAGMENTS:
        path=out/frag/'row_metadata.jsonl'
        if not path.exists():continue
        with path.open() as fp:
            for line in fp:
                row=json.loads(line);ids=row['task_ids'];text=row['normalized_public_instruction']
                for task in ids:
                    find(task);task_rows[task]+=1
                    if task in banned_ids or task.rsplit('_',1)[-1] in banned_suffix:task_reasons[task].add('known_ID_or_suffix_quarantine')
                    if row['excluded_public_instruction_matches']:task_reasons[task].add('known24_public_instruction_overlap')
                    for name,known in benchmark:
                        if known and text and (text==known or known in text or text in known):task_reasons[task].add('benchmark_instruction_overlap:'+name)
                    if text:
                        if text in instruction_owner:union(task,instruction_owner[text])
                        else:instruction_owner[text]=task
                for task in ids[1:]:union(ids[0],task)
    groups=collections.defaultdict(list)
    for task in parent:groups[find(task)].append(task)
    reasons={g:sorted(set().union(*(task_reasons[t] for t in tasks))) for g,tasks in groups.items()}
    eligible=sorted(g for g in groups if not reasons[g]);random.Random(registration['split_rule']['master_seed']).shuffle(eligible);nval=math.ceil(len(eligible)/5);val=set(eligible[:nval])
    mapping={task:{'canonical_group':g,'split':'quarantine' if reasons[g] else 'validation' if g in val else 'train','quarantine_reasons':reasons[g],'all_phase_rows':task_rows[task]} for g,tasks in groups.items() for task in tasks}
    split={'saved_utc':now(),'computed_from':'Only task IDs and public normalized instructions in row_metadata; no label files opened',
           'registration_path':plan['split_registration_path'],'master_seed':registration['split_rule']['master_seed'],
           'allocation_rule':registration['split_rule']['allocation'],'task_mapping':mapping,
           'canonical_groups':{g:sorted(ts) for g,ts in groups.items()},'eligible_group_count':len(eligible),'validation_group_count':len(val),'train_group_count':len(eligible)-len(val),'quarantined_group_count':sum(bool(x)for x in reasons.values()),
           'benchmark_instruction_count':len(benchmark),'benchmark_inventory_path':plan['benchmark_instruction_inventory_path'],
           'model_fit_calls':0,'labels_read_by_split':False}
    write(out/'split_metadata.json',split)
    return {k:split[k]for k in ['eligible_group_count','validation_group_count','train_group_count','quarantined_group_count','benchmark_instruction_count']}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=pathlib.Path,required=True);parser.add_argument('--split-registration',type=pathlib.Path,required=True);args=parser.parse_args()
    for key in PROXIES:os.environ.pop(key,None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    out=args.output;out.mkdir(parents=True,exist_ok=True);freeze=out/'protocol.json'
    if freeze.exists():raise RuntimeError('Once-only expansion already frozen; do not replay')
    plan=frozen_plan(out,args.split_registration);write(freeze,plan)
    write(out/'launch_status.json',{'pid':os.getpid(),'stage':'loading_CPU_tokenizer','utc':now()})
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(TOKENIZER,local_files_only=True)
    excluded={x['task']:x['normalized_instruction'] for x in plan['excluded_public_task_instructions']}
    receipts=[]
    for frag in FRAGMENTS:
        folder=out/frag;folder.mkdir();receipt={'fragment':frag,'started_utc':now(),'automatic_retry':False}
        write(folder/'inherited_source_metadata.json',inherited_metadata(frag));write(out/'launch_status.json',{'pid':os.getpid(),'stage':'downloading','fragment':frag,'utc':now()})
        try:
            download(frag,folder/'rollouts.prefix.zst',receipt)
            write(out/'launch_status.json',{'pid':os.getpid(),'stage':'CPU_streaming_prefix_extraction','fragment':frag,'utc':now()})
            process(frag,folder,tokenizer,excluded,receipt)
        except Exception as error:receipt.update(error_type=type(error).__name__,error=str(error))
        receipt['ended_utc']=now();write(folder/'receipt.json',receipt);receipts.append(receipt)
        print(json.dumps({'event':'fragment_completed','fragment':frag,'rows':receipt.get('rows_complete'),'stats':receipt.get('stats'),'error':receipt.get('error')or receipt.get('parse_stop'),'utc':now()}),flush=True)
    split_counts=save_metadata_only_split(out,plan)
    total=collections.Counter();tasks=collections.defaultdict(collections.Counter)
    for receipt in receipts:
        total.update(receipt.get('stats')or{})
        for task,counts in (receipt.get('task_counts')or{}).items():tasks[task].update(counts)
    summary={'ended_utc':now(),'pid':os.getpid(),'fragment_receipts':receipts,'actual_compressed_bytes':sum(x.get('bytes_read',0) for x in receipts),'totals':dict(total),'task_counts':{k:dict(v) for k,v in tasks.items()},'all_tasks':len(tasks),'mixed_verified_tasks':sum(v['verified_positive']>0 and v['verified_negative']>0 for v in tasks.values()),'source_representative':False,'split_counts':split_counts,'split_metadata_saved_before_result_readback':True,'model_gpu_fit_actor_vm_calls':0,'old_round29_mutated':False}
    write(out/'summary.json',summary);write(out/'launch_status.json',{'pid':os.getpid(),'stage':'terminal','utc':now(),'totals':dict(total)});print(json.dumps({'event':'expansion_terminal','totals':dict(total),'all_tasks':len(tasks),'mixed_verified_tasks':summary['mixed_verified_tasks']}),flush=True)
if __name__=='__main__':main()
