"""Freeze R31 source, then prepare isolated fourth-PREACTION features/labels."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil

from scripts.verified_RL_pairwise_core_round30 import row_key
from scripts.tmax_fourth_preaction_public_renderer_round31 import (
    sections,teacher_candidate_head,CAPS,HEADERS,TOTAL_CAP)

ROOT=Path('/cpfs01/pnx/power_agent')
DEFAULT=ROOT/'artifacts/verified_RL_preact4_rank_round31_20261012'
PACKET=ROOT/'artifacts/tmax_preact4_packet_round31_20261012'
REGISTRATION=ROOT/'artifacts/verified_RL_preact4_split_registration_round31_20261012.json'
R30=ROOT/'artifacts/verified_RL_pairwise_rank_round30_20261012'
OWN=('prepare_verified_RL_preact4_round31.py','encode_verified_RL_preact4_round31.py',
     'fit_verified_RL_preact4_round31.py','queue_verified_RL_preact4_round31.py',
     'tmax_fourth_preaction_public_renderer_round31.py')
REUSED=('verified_RL_pairwise_core_round30.py','tmax_source_ratio_public_renderer.py')


def stamp():return datetime.now(timezone.utc).isoformat()


def write(path,value):
    with path.open('x')as target:
        target.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def freeze(out,packet):
    out.mkdir(parents=True,exist_ok=True)
    if(out/'protocol.json').exists():raise RuntimeError('R31 source freeze exists; no replacement')
    registration=json.loads(REGISTRATION.read_text())
    old=json.loads((R30/'protocol.json').read_text())
    fp=registration['fit_protocol'];vp=registration['validation_protocol']
    assert registration['split_rule']['master_seed']==2026103101
    assert fp['l2']==.01 and fp['fits']==1 and not fp['sign_flip']
    protocol=dict(at=stamp(),phase='R31_source_frozen_no_new_packet_labels_read',
        packet=str(packet),split_registration=registration,
        split_registration_path=str(REGISTRATION),encoder=old['encoder'],
        rendering=dict(segment_token_caps=CAPS,total_token_cap=TOTAL_CAP,headers=HEADERS,
            history_rule='Retain latest3072-token suffix of preceding three actual public exchanges',
            candidate_rule='Actual canonical toolcalls/rawcontent first, realreasoning only remaining candidate2048 quota; never globalprefixtruncate candidate',
            fourth_feedback_tokens=0,information_loss='Older history, long candidate suffixes and reasoning may be absent; full response supplies native domain checks, not capped feature text'),
        training=dict(loss='Equal real task/fragment/step contrast group mean all positive×negative softplus(-theta·difference)+.01/2||theta||²',
            l2=fp['l2'],start='zero theta',optimizer='L-BFGS-B',maxiter=fp['max_iter'],
            ftol=fp['ftol'],gtol=fp['gtol'],fit_count=1,hyperparameter_search=False,
            sign_flip=False,validation_in_training=False,intercept=False),
        validation=dict(bootstrap_seed=vp['whole_task_bootstrap_seed'],
            bootstrap_draws=vp['bootstrap_draws'],primary='Macro defined same-original-task/fragment/step pairAUC',
            instruction_only_tie=.5,singleclassAUC=None,bootstrap_unit='Whole metadata validation alias clusters; keep all phases/pair endpoints'),
        pairing=dict(key=['exact_original_task','fragment','export_step'],instruction_alias_split_only=True,
            phase_proxy_not_exact_checkpoint=True),
        split_scope='Use authoritative R31 allocation: oldseen82/aliases trainonly, unknown sortedshuffle2026103101 80/20, current24+benchmark overlap quarantined; R30val not newval. R29five are prior-round metadata, not additional R31 bans.',
        limits=['Labels condition on historical verified completion and fourth-response eligibility; NULL not0.',
            'Historical pairs have different H3: learns joint(H3,A4) outcome ranking, not sharedprefix causal action advantage.',
            'No fourth tools/feedback, later verifier, taskIDs/phase/reward inserted into renderer.',
            'Teacher/native guide and tool semantics differ; missing resource/clock facts stay unknown.',
            'No old postK4feedback embeddings reused; no currentQ, equilibrium, global posterior or fairagentgain.',
            'Numerical optimizer success reported separately; saved npz is not deployment authorization.'],
        prepare_calls=dict(fit=0,GPU=0,download=0,actor_API=0,VM=0),
        frozen_source=str(out/'frozen_source'),source_files=list(OWN+REUSED))
    frozen=out/'frozen_source';(frozen/'scripts').mkdir(parents=True)
    (frozen/'scripts/__init__.py').write_text('')
    for name in OWN:shutil.copyfile(ROOT/'scripts'/name,frozen/'scripts'/name)
    for name in REUSED:shutil.copyfile(R30/'frozen_source/scripts'/name,frozen/'scripts'/name)
    write(out/'protocol.json',protocol);shutil.copyfile(out/'protocol.json',frozen/'protocol.json')
    shutil.copyfile(REGISTRATION,frozen/'split_registration.json')
    write(out/'source_prepare_receipt.json',dict(at=stamp(),phase='prepared_not_launched',
        launch_cwd=str(frozen),CLI_after_root_review=['/usr/bin/python','-m',
            'scripts.queue_verified_RL_preact4_round31','--output',str(out)],
        environment=dict(CUDA_VISIBLE_DEVICES='2',PYTHONPATH=str(frozen),
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'),
        packet_ready_required=True,actual_source_labels_read=False,actual_GPU_fit_launch=False))
    print(json.dumps(dict(output=str(out),phase='prepared_not_launched',source_files=len(OWN+REUSED))),flush=True)


def lines(path):
    with path.open()as source:
        for line in source:yield json.loads(line)


def prepare_data(out):
    protocol=json.loads((out/'protocol.json').read_text());packet=Path(protocol['packet'])
    if json.loads((packet/'launch_status.json').read_text())['stage']!='terminal':
        raise RuntimeError('Owned packet is not terminal; no partial dataset fit')
    if(out/'data_preparation.json').exists():raise RuntimeError('R31 data already prepared once')
    split=json.loads((packet/'split_metadata.json').read_text());mapping=split['task_mapping']
    if split['master_seed']!=2026103101 or split['split_labels_read']is not False:
        raise RuntimeError('Require registered R31 metadata-only split')
    registration=protocol['split_registration']
    seen=set(registration['old_dev_task_universe'])
    if any(task in seen and m['split']=='validation' for task,m in mapping.items()):
        raise RuntimeError('Previously observed task may not enter new validation')
    if any(m.get('contains_old_R30_dev_alias') and m['split']=='validation' for m in mapping.values()):
        raise RuntimeError('Previously observed instruction alias in new validation')
    plan=json.loads((packet/'protocol.json').read_text());fragments=plan['fragment_list']
    sources=[('old_dev',packet/'old_dev_public_preact4.jsonl',packet/'old_dev_preact4_metadata.jsonl')]
    sources += [('new_packet',packet/f/'public_preact4_new.jsonl',packet/f/'row_metadata_new.jsonl') for f in fragments]
    features=[];allmeta=[];skipped=[];lookup={};allkeys=set()
    with(out/'public_features.jsonl').open('x')as target:
        for population,public_path,metadata_path in sources:
            if not public_path.exists() or not metadata_path.exists():
                raise RuntimeError('Expected owned packet public/metadata files missing')
            meta={row_key(r):r for r in lines(metadata_path)}
            for public in lines(public_path):
                key=row_key(public)
                if key in allkeys:raise RuntimeError('Same archive row duplicated old/new; do not doubleweight')
                allkeys.add(key);m=meta[key];ids=public.get('task_ids')or[]
                maps=[mapping[t]for t in ids];reasons=[]
                if len(ids)!=1:reasons.append('ambiguous_original_task_identity')
                if not maps or any(x['split']=='quarantine'for x in maps):reasons.append('metadata_quarantine')
                if not public.get('available'):reasons.append('missing_causal_fourth_preaction')
                if not public.get('instruction'):reasons.append('missing_original_instruction')
                rendered=None
                if not reasons:
                    try:rendered=sections(public['instruction'],public['earlier_public_turns'],
                        teacher_candidate_head(public['latest_action_raw']))
                    except(ValueError,KeyError)as error:reasons.append('canonical_preaction_parser:'+str(error))
                if rendered is not None and ' '.join(rendered['instruction'].split())!=m['normalized_public_instruction']:
                    raise RuntimeError('Public instruction differs from metadata-only identity inventory')
                item=dict(fragment=key[0],member=key[1],record_index=key[2],task_ids=ids,
                    step=public.get('step'),population=population,feature_available=not reasons,
                    unavailable_reasons=reasons,split=maps[0]['split']if maps else'quarantine',
                    canonical_group=maps[0]['canonical_group']if maps else None,
                    exact_remaining_tokens=None,exact_remaining_seconds=None)
                allmeta.append(item)
                if reasons:skipped.append(item);continue
                fid=len(features);r=dict(feature_id=fid,task=ids[0],fragment=key[0],
                    member=key[1],record_index=key[2],step=public.get('step'),population=population,
                    split=item['split'],canonical_group=item['canonical_group'],sections=rendered,
                    original_public_source=str(public_path),fourth_feedback_excluded=True)
                target.write(json.dumps(r,ensure_ascii=False)+'\n');features.append(r);lookup[key]=fid
    write(out/'metadata_rows_all.json',allmeta);write(out/'feature_unavailable_rows.json',skipped)
    # All public feature files are closed before opening any outcome source.
    old=Path(plan['old_dev_source'])
    labels=[old/f/'labels_separate.jsonl'for f in fragments]+[packet/f/'labels_new_separate.jsonl'for f in fragments]
    count=0
    with(out/'labels_separate.jsonl').open('x')as target:
        for label_path in labels:
            for label in lines(label_path):
                key=row_key(label)
                if key not in allkeys:raise RuntimeError('Official outcome source row missing from public inventory')
                value=dict(feature_id=lookup.get(key),fragment=key[0],member=key[1],record_index=key[2],
                    valid=label['valid_for_verified_binary_auxiliary'],label=label['label'],
                    raw_reward=label['raw_reward'],reasons=label['reasons'],source=str(label_path))
                target.write(json.dumps(value)+'\n');count+=1
    if count!=len(allkeys):raise RuntimeError('Outcome row count differs from complete public inventory')
    shutil.copyfile(packet/'split_metadata.json',out/'metadata_only_split.json')
    write(out/'data_preparation.json',dict(at=stamp(),phase='public_features_and_independent_labels_prepared',
        metadata_rows=len(allmeta),public_feature_rows=len(features),unavailable_rows=len(skipped),label_rows=count,
        public_features_written_before_label_join=True,split_labels_read=False,fit_GPU_API_VM_calls=0,
        old_development_never_new_validation=True,fourth_feedback_feature_tokens=0,
        target='Historical joint(H3,A4) verified-completion outcome ranking; not same-prefix causal actionQ'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--packet',type=Path,default=PACKET)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare-source',action='store_true');modes.add_argument('--prepare-data',action='store_true')
    args=parser.parse_args()
    for key in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    freeze(args.output,args.packet)if args.prepare_source else prepare_data(args.output)


if __name__=='__main__':main()
