"""CPU causal K4 public-state feasibility. Existing inputs only, no labels/fit/model calls."""
import argparse,collections,datetime,json,math,os,pathlib,re,time
from scripts.verified_RL_pairwise_core_round30 import public_instruction,teacher_sections
from scripts.read_tmax_verified_public_prefixes import TOKENIZER

def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2))
def parse_turns(ids,tokenizer,k=4):
    """Only decode complete response heads/adjacent feedback through boundary K."""
    end_id=tokenizer.convert_tokens_to_ids('<|im_end|>')
    assistant=tokenizer.encode('<|im_start|>assistant\n',add_special_tokens=False)
    user_tool=tokenizer.encode('<|im_start|>user\n<tool_response>',add_special_tokens=False)
    separator=tokenizer.encode('\n',add_special_tokens=False)
    cursor=0;public_end=0;turns=[];reason=None;grader_at=None
    for idx in range(1,k+1):
        if idx>1:
            # Native archived framing inserts one newline between toolend and assistantrole.
            if ids[cursor:cursor+len(separator)]==separator:cursor+=len(separator)
            if ids[cursor:cursor+len(assistant)]!=assistant:
                reason='early_end_before_assistant' if cursor>=len(ids) else 'unexpected_next_assistant_role_boundary';break
            cursor+=len(assistant)
        try:head_end=ids.index(end_id,cursor)
        except ValueError:reason='incomplete_assistant_response_before_boundary';break
        raw_head=tokenizer.decode(ids[cursor:head_end],skip_special_tokens=False);feedback_start=head_end+1
        if ids[feedback_start:feedback_start+len(user_tool)]!=user_tool:
            reason='no_immediately_corresponding_tool_feedback';break
        try:feedback_end=ids.index(end_id,feedback_start)
        except ValueError:reason='incomplete_immediately_corresponding_tool_feedback';break
        wrapped=tokenizer.decode(ids[feedback_start:feedback_end+1],skip_special_tokens=False)
        match=re.fullmatch(r'<\|im_start\|>user\n<tool_response>(.*?)</tool_response>\n?<\|im_end\|>',wrapped,re.S)
        if match is None:reason='unexpected_public_feedback_wrapper';break
        feedback=match[1]
        # Do not retain grader stdout, even when it is causally the next tool response.
        if 'Test execution complete.' in feedback and 'Reward:' in feedback:
            reason='official_grader_before_public_K4';grader_at=idx;break
        exitcode=re.findall(r'\(exit_code=(-?\d+)\)',feedback)
        turn={'exchange_index':idx,'assistant_raw':raw_head,'feedback_raw':feedback,
              'feedback_kind':'public_bash_observation_with_exit_status' if exitcode else 'public_feedback_without_execution_status',
              'observed_exit_status':int(exitcode[-1]) if exitcode else None,
              'original_tokenstream_span':{'assistant_start':cursor,'assistant_end_exclusive':head_end,'feedback_start':feedback_start,'feedback_end_exclusive':feedback_end+1},
              'tool_semantics':'Original persistent bash or explicit actual harness rejection; no renamed terminal semantics'}
        turns.append(turn);cursor=feedback_end+1;public_end=cursor
    available=len(turns)==k
    return {'available':available,'completed_public_exchanges':len(turns),'unavailable_reason':None if available else reason,
            'privileged_grader_encountered_at_exchange':grader_at,'public_turns':turns,
            'tokenstream_positions_consumed_through_last_public_feedback':public_end,
            'all_later_assistant_and_feedback_bodies_not_decoded':True}
def command_cues(command):
    # Descriptive lexical cues only, not a classifier/test-result inference.
    cues={
        'inspection_or_read':r'(?:^|[;\n&|]\s*)\s*(?:ls|pwd|find|cat|head|tail|grep|rg|file|stat|nl|wc|readlink)\b|\bsed\s+-n\b',
        'write_or_edit':r'\bsed\s+-i\b|\b(?:tee|touch|patch)\b|(?<![=>])>{1,2}\s*[^&\s]|\bcat\s+<<',
        'program_execution_or_build':r'(?:^|[;\n&|]\s*)\s*(?:python\d*|bash|sh|pytest|make|gcc|g\+\+|cmake|ctest|npm|cargo)\b',
        'package_or_network_install':r'\b(?:pip\d*|apt(?:-get)?|conda|curl|wget)\b',
        'submit_marker':r'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}
    found=[name for name,pattern in cues.items() if re.search(pattern,command)]
    return found or ['other_no_listed_lexical_cue']
def repeat_summary(counter):
    n=sum(counter.values());pairs=n*(n-1)//2
    return {'rows':n,'unique':len(counter),'largest_exact_class_rows':max(counter.values(),default=0),
            'mode_fraction':max(counter.values(),default=0)/n if n else None,
            'same_exact_value_pair_fraction':sum(v*(v-1)//2 for v in counter.values())/pairs if pairs else None}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=pathlib.Path,default=pathlib.Path('artifacts/tmax_verified_rollout_expansion_round30_20261012'));ap.add_argument('--output',type=pathlib.Path,default=pathlib.Path('artifacts/tmax_public_stage4_feasibility_round30_20261012'));args=ap.parse_args()
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise RuntimeError('Preserve once-only diagnostic; do not overwrite')
    split=json.loads((args.source/'split_metadata.json').read_text());plan=json.loads((args.source/'protocol.json').read_text())
    protocol={'created_utc':stamp(),'source':str(args.source),'state':'frozen_before_CPU_K4_extraction','scope':'New developmental representation hypothesis AFTER R30 sourceK1 validation result; old validation no longer new independent screen',
              'boundary':'4 complete assistant responses each followed immediately by complete PUBLIC toolfeedback; stop at fourthfeedback before fifthassistant',
              'counting':'Structured exchange count, including explicit actual rejection if present; not assumed four successful bash executions',
              'ChatML_separator':'Supports actual single newline before subsequent assistantrole; observed rawIDs198,248045,74455,198; no actor/XML format repair',
              'earlier_parser_attempt_preserved':'artifacts/tmax_public_stage4_feasibility_round30_20261012 (before observed newline support; zeroK4 was parser failure, not data conclusion)',
              'grader_law':'Any official grader completion+reward feedback at/before4 is unavailable; preserve earlier public turns and no grader body',
              'public_schema':{'instruction':'Original firstuser public instruction with exactly observed shared wrapper removed','earlier_public_turns':'Exchanges1..3, each separate actual action+observation','latest_action_raw':'Fourthcomplete assistantresponse only','latest_feedback_raw':'Fourthcomplete immediately corresponding PUBLIC observation only'},
              'future_rendering_requirement':'Latest4 action/feedback MUST get independent reserved token budgets; do not append4turns then take old initial_head4096 prefix. No encoder/truncation performed now.',
              'resource_law':'Tokenstream positions include environment and formatting tokens, not paid actor generation; exact used/remaining/time/deadline unknown. No guessed budget.',
              'first_command_comparison':'Exact parsed parameter command with outer whitespace stripped only; no whitespace/syntax canonicalization; compare exact feedback and joint(command,feedback)',
              'cue_law':'Predeclared multi-label lexical inspection/read, write/edit, program execution/build, package/network installation, submission cues; no success inference',
              'splits':'Reuse immutable prior task alias allocation for developmental coverage only; no new train/val assignment',
              'labels':'Not read/joined in this preparation; existing unverified outcomes remain unchanged/null, no new reward inference',
              'network_gpu_encoder_fit_actor_vm_calls':0,'old_R30_pipeline_changed':False}
    write(out/'protocol.json',protocol)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(TOKENIZER,local_files_only=True)
    stats=collections.Counter();reasons=collections.Counter();cues=collections.Counter();task_command=collections.defaultdict(collections.Counter);task_feedback=collections.defaultdict(collections.Counter);task_joint=collections.defaultdict(collections.Counter);phase_command=collections.defaultdict(collections.Counter);phase_feedback=collections.defaultdict(collections.Counter);phase_joint=collections.defaultdict(collections.Counter);coverage=collections.defaultdict(collections.Counter);feedbacktypes=collections.Counter();started=time.perf_counter()
    with (out/'public_stage4_states.jsonl').open('x') as pub,(out/'stage4_metadata_all.jsonl').open('x') as metadata,(out/'public_first_action_descriptions.jsonl').open('x') as firstfp:
        for fragment in plan['fragment_list']:
            folder=args.source/fragment
            meta=[json.loads(line)for line in (folder/'row_metadata.jsonl').open()]
            with (folder/'raw_rollout_rows.jsonl').open() as fp:
                for i,line in enumerate(fp):
                    raw=json.loads(line);m=meta[i];identity={key:m[key]for key in ['fragment','member','record_index','task_ids','step','sample_idx','prompt_idx']};assert raw.get('step')==m['step']
                    task=m['task_ids'][0] if len(m['task_ids'])==1 else None;allocation=split['task_mapping'][task]if task else {'split':'quarantine','canonical_group':None}
                    parsed=parse_turns(raw['response_tokens'],tokenizer)
                    stats['rows']+=1;stats['K4_available']+=parsed['available'];stats['completed_public_exchanges']+=parsed['completed_public_exchanges']
                    coverage[(task,fragment,m['step'],allocation['split'])]['rows']+=1;coverage[(task,fragment,m['step'],allocation['split'])]['K4_available']+=parsed['available']
                    if not parsed['available']:reasons[parsed['unavailable_reason']]+=1
                    instruction,instruction_extraction=public_instruction(tokenizer.decode(raw['prompt_tokens'],skip_special_tokens=False))
                    assert instruction is not None and ' '.join(instruction.split())==m['normalized_public_instruction']
                    stage=dict(identity,available=parsed['available'],public_instruction=instruction,
                               earlier_public_turns=parsed['public_turns'][:3],
                               latest_action_raw=parsed['public_turns'][3]['assistant_raw']if parsed['available']else None,
                               latest_feedback_raw=parsed['public_turns'][3]['feedback_raw']if parsed['available']else None,
                               tool_semantics='Original persistentbash and actual returned feedback, no bash/tmux relabeling',
                               no_future_or_official_grader_in_inputs=True)
                    audit=dict(identity,split=allocation['split'],canonical_group=allocation['canonical_group'],
                               available=parsed['available'],unavailable_reason=parsed['unavailable_reason'],completed_public_exchanges=parsed['completed_public_exchanges'],
                               privileged_grader_encountered_at_exchange=parsed['privileged_grader_encountered_at_exchange'],
                               tokenstream_positions_consumed_through_last_public_feedback=parsed['tokenstream_positions_consumed_through_last_public_feedback'],
                               exact_actor_tokens_used=None,exact_remaining_tokens=None,exact_time_remaining_seconds=None,
                               response_logprob_mask_not_available=True,not_a_new_validation_cohort=True,
                               source_all_later_bodies_not_decoded=True)
                    pub.write(json.dumps(stage,ensure_ascii=False)+'\n');metadata.write(json.dumps(audit)+'\n')
                    for turn in parsed['public_turns']:feedbacktypes[turn['feedback_kind']]+=1
                    if parsed['public_turns']:
                        turn=parsed['public_turns'][0]
                        fake_public={'public_prompt':'<|im_start|>user\n'+instruction+'<|im_end|>','first_assistant_raw':turn['assistant_raw'],'first_tool_feedback_raw':'<|im_start|>user\n<tool_response>'+turn['feedback_raw']+'</tool_response>\n<|im_end|>'}
                        try:
                            sections,_=teacher_sections(fake_public);head=json.loads(sections['initial_head']);bash=[x['arguments'].get('command')for x in head['tool_calls']if x['name']=='bash'];command=bash[0]if len(bash)==1 and isinstance(bash[0],str)else None
                        except ValueError:command=None
                        if command is not None:
                            flags=command_cues(command);cues.update(flags);stats['first_bash_command_parsed']+=1
                            feedback=turn['feedback_raw'];phase=(task,fragment,m['step'])
                            task_command[task][command]+=1;task_feedback[task][feedback]+=1;task_joint[task][(command,feedback)]+=1
                            phase_command[phase][command]+=1;phase_feedback[phase][feedback]+=1;phase_joint[phase][(command,feedback)]+=1
                            firstfp.write(json.dumps(dict(identity,command=command,actual_first_feedback=feedback,lexical_cues=flags,no_test_success_claim=True),ensure_ascii=False)+'\n')
                    if stats['rows']%500==0:print(json.dumps({'CPU_rows':stats['rows'],'K4_available':stats['K4_available'],'seconds':time.perf_counter()-started}),flush=True)
    taskrows=[dict(task=t,split=split['task_mapping'][t]['split'],command=repeat_summary(c),feedback=repeat_summary(task_feedback[t]),command_feedback=repeat_summary(task_joint[t]))for t,c in task_command.items()]
    phaserows=[dict(task=p[0],fragment=p[1],step=p[2],command=repeat_summary(c),feedback=repeat_summary(phase_feedback[p]),command_feedback=repeat_summary(phase_joint[p]))for p,c in phase_command.items()]
    def means(rows):
        return {kind:float(sum(x[kind]['same_exact_value_pair_fraction']for x in rows if x[kind]['same_exact_value_pair_fraction']is not None)/sum(x[kind]['same_exact_value_pair_fraction']is not None for x in rows))for kind in ['command','feedback','command_feedback']}
    coverage_rows=[dict(task=t,fragment=f,step=s,split=sp,**dict(c))for (t,f,s,sp),c in coverage.items()]
    report={'finished_utc':stamp(),'CPU_seconds':time.perf_counter()-started,'counts':dict(stats),'unavailable_reasons':dict(reasons),'lexical_cue_row_counts_multi_label':dict(cues),'observed_public_feedback_kinds':dict(feedbacktypes),
            'task_groups_any_K4':len({r['task']for r in coverage_rows if r.get('K4_available',0)>0}),
            'task_phase_groups_any_K4':sum(r.get('K4_available',0)>0 for r in coverage_rows),
            'task_groups_none_K4':len({r['task']for r in coverage_rows})-len({r['task']for r in coverage_rows if r.get('K4_available',0)>0}),
            'coverage_rows':coverage_rows,'first_action_within_task_repetition':taskrows,'first_action_within_task_phase_repetition':phaserows,
            'task_macro_samevalue_pair_fractions':means(taskrows),'task_phase_macro_samevalue_pair_fractions':means(phaserows),
            'no_outcome_labels_read':True,'network_gpu_encoder_fit_actor_vm_calls':0,'developmental_only':True,'conditional_K4_survival_and_verified_completion_selection_not_unconditional_Q':True,
            'future_rendering':'Instruction / latestaction4 / latestfeedback4 separately budgeted before optional oldercontext; no old4turnconcatheadcap'}
    write(out/'summary.json',report);print(json.dumps({k:report[k]for k in ['CPU_seconds','counts','unavailable_reasons','task_groups_any_K4','task_phase_groups_any_K4','task_macro_samevalue_pair_fractions']}),flush=True)
if __name__=='__main__':main()
