"""Freeze source, then metadata-split public inputs and independent labels."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

from scripts.verified_RL_pairwise_core_round30 import row_key, public_instruction, teacher_sections
from scripts.tmax_K1_source_public_renderer import HEADERS

ROOT = Path('/cpfs01/pnx/power_agent')
DEFAULT = ROOT/'artifacts/verified_RL_pairwise_rank_round30_20261012'
EXPANSION = ROOT/'artifacts/tmax_verified_rollout_expansion_round30_20261012'
REGISTRATION = ROOT/'artifacts/verified_RL_pairwise_split_registration_round30_20261012.json'
FILES = ('verified_RL_pairwise_core_round30.py', 'prepare_verified_RL_pairwise_round30.py',
    'encode_verified_RL_pairwise_round30.py', 'fit_verified_RL_pairwise_round30.py',
    'queue_verified_RL_pairwise_round30.py', 'verify_verified_RL_pairwise_prepare_round30.py', 'tmax_K1_source_public_renderer.py',
    'tmax_source_ratio_public_renderer.py')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def freeze(out, expansion):
    out.mkdir(parents=True, exist_ok=True)
    path = out/'protocol.json'
    if path.exists():
        raise RuntimeError('Source preparation already exists; preserve original one-fit registration')
    old = json.loads((ROOT/'artifacts/tmax_K1_source_density_round27_20261012/protocol.json').read_text())
    registration = json.loads(REGISTRATION.read_text())
    encoder = copy.deepcopy(old['encoder'])
    encoder.update(physical_gpu=2, GPU_gate='Wait for at least24GiB free on physicalGPU2; never change GPU0/1 or services')
    protocol = dict(at=stamp(), phase='source_frozen_before_new_pair_data_read',
        split_registration=registration, split_registration_path=str(REGISTRATION),
        expansion=str(expansion), output=str(out), actor_calls=0, model_API_calls=0, VM_calls=0,
        encoder=encoder, rendering=dict(segment_token_caps=dict(instruction=2048, initial_head=4096,
            first_action_feedback=2048), total_token_cap=8192, headers=HEADERS,
            source='Only first original user instruction, canonical JSON of actual raw first assistant (reasoning/content/original named tool_calls), adjacent teacher persistent bash output',
            parser='Exact observed ChatML/tool wrappers removed; original raw content/XML retained, no format repair. Unparseable input stays unavailable, not fabricated.',
            full_public_prompt_audit_only=True, future_official_grader_label_IDs_phase_not_inserted=True,
            total_cap_includes_headers=True, uncertainty='Teacher decoder local9B; original tokenizer revision parity unknown'),
        pairing=dict(identity=['exact_original_teacher_task', 'fragment_runfamily', 'exported_step'],
            instruction_alias_for_split_only=True,
            exact_behavior_phase_not_proved='Fragment/step proxy; original per-token policy checkpoint and resource fields unknown'),
        training=dict(loss='Mean over real verified train contrast groups of mean all positive×negative softplus(-theta·(e_positive-e_negative)) + .01/2 ||theta||²',
            l2=.01, start='zero theta', optimizer='L-BFGS-B', maxiter=2000, ftol=1e-12, gtol=1e-8,
            fit_count=1, hyperparameter_search=False, sign_flip=False, validation_in_training=False,
            intercept='No scalar or task intercept: all pair differences cancel any constant',
            single_label_and_NULL_groups='Retained coverage, loss weight0 and AUC undefined'),
        validation=dict(primary='Equal contrast task-phase group macro pair AUC',
            instruction_only_baseline='Same group constant score, tie.5; single-class AUC undefined',
            bootstrap_seed=2026103002, bootstrap_draws=2000,
            bootstrap_unit='Whole metadata eligible validation alias-task cluster, all phases together',
            no_quality_based_retry=True),
        limits=['131 previously read old samples dev-only;29 quarantined teacher/current/next task identities excluded.',
            'Binary labels require actual official completion in historical teacher runs; raw zero without that evidence stays NULL.',
            'Ranking among verified-completion prefixes; not absolute probability/current Q or policy importance sampling.',
            'No actor weights/service update, deployment or agent gain implied by source AUC.',
            'No remainingtime/token budget imputed from step_count; instruction aliases are metadata-only split protection.'])
    frozen = out/'frozen_source';(frozen/'scripts').mkdir(parents=True)
    (frozen/'scripts/__init__.py').write_text('')
    for name in FILES:
        shutil.copyfile(ROOT/'scripts'/name, frozen/'scripts'/name)
    write(path, protocol);write(frozen/'protocol.json', protocol)
    shutil.copyfile(REGISTRATION, frozen/'split_registration.json')
    receipt = dict(at=stamp(), phase='prepared_not_launched', source_snapshot=str(frozen),
        protocol=str(path), source_files=list(FILES), encoder_calls=0, fit_calls=0,
        CLI_after_root_review=['/usr/bin/python', '-m',
            'scripts.queue_verified_RL_pairwise_round30', '--output', str(out)],
        launch_cwd=str(frozen), environment=dict(CUDA_VISIBLE_DEVICES='2',
            PYTHONPATH=str(frozen), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            unset_proxy_names=['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']))
    write(out/'source_prepare_receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


def prepare_data(out):
    protocol = json.loads((out/'protocol.json').read_text())
    expansion = Path(protocol['expansion'])
    status = json.loads((expansion/'launch_status.json').read_text())
    if status['stage'] != 'terminal':
        raise RuntimeError('Expansion still live; metadata split/data preparation must wait')
    split = json.loads((expansion/'split_metadata.json').read_text())
    if split['labels_read_by_split'] is not False:
        raise RuntimeError('Require original metadata-only split before any outcome join')
    if (out/'data_preparation.json').exists():
        raise RuntimeError('Data already prepared once; preserve original rows')
    plan = json.loads((expansion/'protocol.json').read_text())
    all_meta, features, skipped = [], [], []
    feature_lookup = {}
    # No labels file is opened until all public feature records are completed.
    with (out/'public_features.jsonl').open('x') as public_target:
        for fragment in plan['fragment_list']:
            folder = expansion/fragment
            metadata_path = folder/'row_metadata.jsonl'
            if not metadata_path.exists():
                continue
            metadata = {row_key(r): r for r in map(json.loads, metadata_path.open())}
            for public in map(json.loads, (folder/'public_causal_prefixes.jsonl').open()):
                key = row_key(public);meta = metadata[key]
                task_ids = public.get('task_ids') or []
                instruction, extraction = public_instruction(public['public_prompt'])
                mapping = [split['task_mapping'][t] for t in task_ids]
                reasons = []
                if len(task_ids) != 1:reasons.append('ambiguous_original_task_identity')
                if not mapping or any(m['split']=='quarantine' for m in mapping):reasons.append('metadata_quarantine')
                if instruction is None:reasons.append('no_original_user_instruction')
                if not public.get('first_assistant_raw'):reasons.append('missing_first_assistant')
                if not public.get('first_tool_feedback_raw'):reasons.append('missing_causal_public_feedback')
                sections=None
                if not reasons:
                    try:sections,extraction=teacher_sections(public)
                    except ValueError as error:reasons.append('canonical_public_parser: '+str(error))
                if sections is not None and ' '.join(sections['instruction'].split()) != meta['normalized_public_instruction']:
                    raise RuntimeError('Feature instruction differs from actual metadata-only split instruction')
                item = dict(fragment=key[0], member=key[1], record_index=key[2],
                    task_ids=task_ids, step=public.get('step'), feature_available=not reasons,
                    unavailable_reasons=reasons, original_metadata=meta,
                    split=mapping[0]['split'] if mapping else 'quarantine',
                    canonical_group=mapping[0]['canonical_group'] if mapping else None)
                all_meta.append(item)
                if reasons:
                    skipped.append(item);continue
                feature_id = len(features)
                value = dict(feature_id=feature_id, fragment=key[0], member=key[1], record_index=key[2],
                    task=task_ids[0], step=public.get('step'),
                    split=mapping[0]['split'], canonical_group=mapping[0]['canonical_group'],
                    sections=sections,
                    instruction_extraction=extraction, original_full_public_prompt_audit_path=str(folder/'public_causal_prefixes.jsonl'),
                    no_future_or_outcome_fields_in_sections=True, exact_resource_fields_unknown=True)
                public_target.write(json.dumps(value, ensure_ascii=False)+'\n')
                features.append(value);feature_lookup[key] = feature_id
    write(out/'metadata_rows_all.json', all_meta)
    write(out/'feature_unavailable_rows.json', skipped)
    # Public feature text file is closed and persisted before the independent label join.
    label_records = []
    with (out/'labels_separate.jsonl').open('x') as target:
        for fragment in plan['fragment_list']:
            path = expansion/fragment/'labels_separate.jsonl'
            if not path.exists():continue
            for label in map(json.loads, path.open()):
                item = dict(feature_id=feature_lookup.get(row_key(label)), fragment=label['fragment'],
                    member=label['member'], record_index=label['record_index'],
                    valid=label['valid_for_verified_binary_auxiliary'], label=label['label'],
                    raw_reward=label['raw_reward'], reasons=label['reasons'],
                    original_label_audit_path=str(path))
                target.write(json.dumps(item)+'\n');label_records.append(item)
    shutil.copyfile(expansion/'split_metadata.json', out/'metadata_only_split.json')
    report = dict(at=stamp(), phase='public_features_and_independent_labels_prepared',
        metadata_rows=len(all_meta), public_feature_rows=len(features),
        feature_unavailable_rows=len(skipped), label_audit_rows=len(label_records),
        public_features_written_before_label_join=True, split_labels_read=False,
        eligible_groups=split['eligible_group_count'], validation_groups=split['validation_group_count'],
        split_source=str(expansion/'split_metadata.json'), row_join_fields=['fragment','member','record_index'],
        encoder_calls=0, fit_calls=0, actor_API_VM_calls=0,
        instruction_only_constant_within_pair_group=all(
            len({r['sections']['instruction']for r in features if (r['task'],r['fragment'],r['step'])==group})==1
            for group in {(r['task'],r['fragment'],r['step'])for r in features}),
        scope='All metadata eligible groups retained in split; usable causal features and verified labels only affect contrast coverage, not membership')
    write(out/'data_preparation.json', report)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--expansion', type=Path, default=EXPANSION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-source', action='store_true')
    mode.add_argument('--prepare-data', action='store_true')
    args = parser.parse_args()
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key, None)
    freeze(args.output, args.expansion) if args.prepare_source else prepare_data(args.output)


if __name__ == '__main__':main()
