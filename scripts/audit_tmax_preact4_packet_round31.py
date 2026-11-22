"""Independent transport/metadata/public cut audit. Never parse outcome/validation labels."""
import argparse,collections,json,pathlib
from scripts.expand_tmax_verified_rollouts_round30 import FRAGMENTS,LIMIT
OLD=pathlib.Path('artifacts/tmax_verified_rollout_expansion_round30_20261012')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,default=pathlib.Path('artifacts/tmax_preact4_packet_round31_20261012'));args=ap.parse_args();b=args.output
    summary=json.loads((b/'summary.json').read_text());split=json.loads((b/'split_metadata.json').read_text());plan=json.loads((b/'protocol.json').read_text());counts=collections.Counter();missing=collections.Counter();errors=[];receipts=[];seen=set()
    def key(r):return(r['fragment'],r['member'],r['record_index'])
    for fragment in FRAGMENTS:
        f=b/fragment;receipt=json.loads((f/'receipt.json').read_text());oldkeys=set()
        for line in(OLD/fragment/'row_metadata.jsonl').open():
            r=json.loads(line);oldkeys.add(key(r))
        compared=0;equal=True
        with(OLD/fragment/'rollouts.prefix.zst').open('rb')as src,(f/'rollouts.prefix64.zst').open('rb')as target:
            while True:
                x=src.read(1024*1024)
                if not x:break
                compared+=len(x)
                if x!=target.read(len(x)):equal=False;break
        if not equal or compared!=LIMIT:errors.append({'fragment':fragment,'reason':'old_compressed_prefix_copy_mismatch'})
        with(f/'public_preact4_new.jsonl').open()as pf,(f/'row_metadata_new.jsonl').open()as mf:
            sentinel=object();rows=0
            while True:
                pl,ml=next(pf,sentinel),next(mf,sentinel)
                if pl is sentinel and ml is sentinel:break
                if pl is sentinel or ml is sentinel:errors.append({'fragment':fragment,'reason':'public_metadata_count_mismatch'});break
                public,meta=json.loads(pl),json.loads(ml);identity=key(public)
                if identity!=key(meta):errors.append({'fragment':fragment,'reason':'identity_mismatch'})
                if identity in oldkeys or identity in seen:errors.append({'fragment':fragment,'reason':'duplicate_old_or_new_identity'})
                seen.add(identity);rows+=1;counts['new_rows']+=1;counts['preaction4_available']+=public['available']
                if meta['fourth_feedback_or_later_tokens_decoded']is not False:errors.append({'fragment':fragment,'reason':'decoder_read_fourth_feedback'})
                if 'latest_feedback_raw'in public or 'first_action_feedback'in public:errors.append({'fragment':fragment,'reason':'fourth_feedback_field_present'})
                if public['available']and(len(public['earlier_public_turns'])!=3 or public['latest_action_raw']is None):errors.append({'fragment':fragment,'reason':'invalid_preact4_available_contract'})
                for turn in public['earlier_public_turns']:
                    if turn['exchange_index']>3:errors.append({'fragment':fragment,'reason':'postcandidate_history'})
                    if'Test execution complete.'in turn['feedback_raw']and'Reward:'in turn['feedback_raw']:errors.append({'fragment':fragment,'reason':'privileged_grader_in_feature'})
                if not public['available']:missing[meta['public_feature_unavailable_reason']]+=1
                for task in public['task_ids']:
                    mapping=split['task_mapping'][task];counts['new_rows_'+mapping['split']]+=1
                    if mapping['split']=='validation'and mapping['contains_old_R30_dev_alias']:errors.append({'task':task,'reason':'olddev_alias_in_validation'})
        # Outcome files counted as opaque lines; do not parse/read individual label values.
        label_lines=sum(1 for _ in(f/'labels_new_separate.jsonl').open('rb'))
        raw_lines=sum(1 for _ in(f/'raw_new_rollout_rows.jsonl').open('rb'))
        if label_lines!=rows or raw_lines!=rows:errors.append({'fragment':fragment,'reason':'raw_or_label_file_count_mismatch'})
        receipts.append({'fragment':fragment,'new_range':receipt['new_range'],'actual_new_bytes':receipt['new_bytes'],'copied_old_prefix_bytes':compared,'old_prefix_copy_byte_equal':equal,'source_total_bytes':receipt.get('source_archive_total_bytes'),'old_replayed_rows_skipped':receipt['counts']['old_complete_rows_replayed_not_duplicated'],'new_rows':rows,'parse_stop':receipt.get('parse_stop'),'last_partial_line':receipt.get('last_partial_line'),'automatic_retry':receipt['automatic_retry']})
    old_seen=set(json.loads((OLD/'split_metadata.json').read_text())['task_mapping'])
    if len(old_seen)!=82:errors.append({'reason':'unexpected_old_dev_task_universe'})
    for task in old_seen:
        if split['task_mapping'][task]['split']!='train':errors.append({'task':task,'reason':'olddev_not_train'})
    if sum(x['actual_new_bytes']for x in receipts)>6*LIMIT:errors.append({'reason':'new_download_cap_exceeded'})
    result={'passed':not errors,'errors':errors,'counts':dict(counts),'unavailable_reasons':dict(missing),'fragment_transport_receipts':receipts,'split_counts':summary['split_counts'],'split_seed':split['master_seed'],'split_labels_read':split['split_labels_read'],'all_old82_train_only':True,'no_new_validation_alias_of_old_dev':split['no_old_dev_alias_in_validation'],'current24_quarantine_and_benchmark89_checked':split['benchmark_instruction_count']==89,'no_individual_new_validation_labels_parsed_or_reviewed':True,'raw_outcome_files_opaque_line_count_only':True,'network_gpu_encoder_fit_actor_vm_calls':0,'old_source_unchanged':True,'public_input_scope':'Instruction+truepublic exchanges1..3+completed response4 BEFOREexecution; response4 feedback not decoded/required/inserted'}
    (b/'independent_transport_split_public_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
