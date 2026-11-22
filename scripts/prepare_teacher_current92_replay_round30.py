"""Prepare frozen current92 replay; optional future reviewed encoding/scoring.

Default preparation performs no tokenizer/model/scoring/fit or network calls.
The explicit run mode is for root's later reviewed launch, not used in preparation.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
TEACHER = ROOT/'artifacts/verified_RL_pairwise_rank_round30_20261012'
INVENTORY = ROOT/'artifacts/independent_teacher_current_replay_inventory_round30_20261012'
DEFAULT = ROOT/'artifacts/teacher_current92_frozen_rank_replay_round30_20261012'
SOURCE_FILES = ('encode_verified_RL_pairwise_round30.py',
                'tmax_K1_source_public_renderer.py', 'tmax_source_ratio_public_renderer.py')
OWN_FILES = ('prepare_teacher_current92_replay_round30.py',
             'score_teacher_current92_replay_round30.py')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    with path.open('x') as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise RuntimeError('Replay preparation exists; preserve the original freeze')
    source = json.loads((TEACHER/'protocol.json').read_text())
    manifest = json.loads((INVENTORY/'manifest.json').read_text())
    rows = [json.loads(s) for s in (INVENTORY/'public_K1_sections.jsonl').read_text().splitlines()]
    assert len(rows) == 92 and all(r['status']=='public_K1_extracted' for r in rows)
    assert len({(r['pair_id'],r['role']) for r in rows}) == 92
    assert source['rendering']['segment_token_caps'] == dict(
        instruction=2048, initial_head=4096, first_action_feedback=2048)
    assert source['rendering']['total_token_cap'] == 8192
    public = [dict(feature_id=i, pair_id=r['pair_id'], role=r['role'],
                   task=r['task'], family=r['family'],model=r['model'],
                   resource_stratum=r['resource_stratum'], sections=r['sections'])
              for i,r in enumerate(rows)]
    with (out/'public_features.jsonl').open('x') as target:
        target.write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in public))
    shutil.copyfile(INVENTORY/'labels_separate.jsonl',out/'labels_separate.jsonl')
    shutil.copyfile(INVENTORY/'manifest.json',out/'inventory_readback.json')
    frozen = out/'frozen_source'
    (frozen/'scripts').mkdir(parents=True)
    (frozen/'scripts/__init__.py').write_text('')
    for name in SOURCE_FILES:
        shutil.copyfile(TEACHER/'frozen_source/scripts'/name,frozen/'scripts'/name)
    for name in OWN_FILES:
        shutil.copyfile(ROOT/'scripts'/name,frozen/'scripts'/name)
    protocol = dict(at=stamp(), phase='prepared_before_source_theta_read_and_replay_scoring',
        encoder=source['encoder'], rendering=source['rendering'],
        source_teacher_protocol=str(TEACHER/'protocol.json'),
        source_fit_manifest=str(TEACHER/'fit_manifest.json'),
        expected_source_theta=str(TEACHER/'frozen_verified_pair_ranking_not_deployed.npz'),
        theta_copied_or_read_at_prepare=False, source_validation_results_read_at_prepare=False,
        source_theta_rule='Only accept original one-fit completed optimizer-success theta. Copy byte-equal once before replay encoding/scoring; no replacement, sign flip, refit or AUC gate.',
        labels_already_seen=True, prospective_independent_confirmation=False,
        source_theta_will_be_frozen_before_first_replay_score=True,
        replay_labels_are_not_new_blinded_labels=True,
        public_rows=92, pair_records=manifest['pairs'],
        frozen_contrast_pairs=[p['pair_id'] for p in manifest['pairs'] if p['contrast']],
        contrast_pair_count=7, unique_contrast_task_clusters=3,
        scoring=dict(potential='e dot original theta',secondary_minus_primary='s1-s0',
            hard_choice='role1 iff s1>s0; ties role0, no random or temperature fit',
            uniform_reference='(y0+y1)/2 only when both recorded labels are valid',
            primary_reference='y0 only when both recorded labels are valid',
            NULL='No reward comparison/selection gain when either label NULL; preserve both labels and score difference.',
            summaries='Separate pi_H high, pi_H low, pi_M low and Q35/Q36. Valid-only means and fixed8 known contributions both named explicitly; no missing=0 mean.',
            uncertainty='No seven-independent-pair binomial/CI. Three task identities repeated across policies/prior; individual contrast readback only.'),
        limits=['Previous development labels seen; no independent confirmation.',
            'Policy-specific collection outcomes differ from future K1 fixed-budget/clock selection law.',
            'pi_M labels condition on valid positive-budget K4 bridge commit and after-both grading.',
            'Replay hard-selected rewards are retrospective collected outcomes, not fair executable gain.',
            'No encoder cache reuse from old K1 renderer or three concatenated segments. New exact source renderer embeddings required.',
            'Source/native tool schemas preserve their original different semantics; no persistent-bash relabeling of native keystrokes.'],
        prepare_calls=dict(encoder=0,tokenizer=0,fit=0,scoring=0,API=0,VM=0),
        frozen_source=str(frozen), frozen_source_files=list(SOURCE_FILES+OWN_FILES),
        automatic_retry=False)
    write(out/'protocol.json',protocol)
    shutil.copyfile(out/'protocol.json',frozen/'protocol.json')
    write(out/'prepare_receipt.json',dict(at=stamp(),phase='prepared_not_launched',
        launch_cwd=str(frozen), CLI_after_root_review=[sys.executable,'-m',
            'scripts.prepare_teacher_current92_replay_round30','--output',str(out),'--run-reviewed'],
        environment=dict(CUDA_VISIBLE_DEVICES='2',PYTHONPATH=str(frozen),
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'),
        launch_now=False, source_theta_read=False, actual_92_reencoding_required=True))
    print(json.dumps(dict(output=str(out),phase='prepared_not_launched',rows=92,contrast_pairs=7)),flush=True)


def run_reviewed(out):
    # This branch is intentionally not executed by the independent preparer.
    protocol=json.loads((out/'protocol.json').read_text())
    if (out/'launch_once.json').exists():
        raise RuntimeError('Replay once receipt exists; no automatic retry')
    fit=json.loads(Path(protocol['source_fit_manifest']).read_text())
    if fit.get('phase')!='one_fixed_pair_fit_complete' or fit.get('optimizer_success') is not True:
        raise RuntimeError('Source original optimizer has not completed successfully; no replay launch')
    frozen=Path(protocol['frozen_source'])
    for name in SOURCE_FILES:
        if (frozen/'scripts'/name).read_bytes() != (TEACHER/'frozen_source/scripts'/name).read_bytes():
            raise RuntimeError('Frozen source encoder/helper bytes differ')
    for name in OWN_FILES:
        if (frozen/'scripts'/name).read_bytes() != (ROOT/'scripts'/name).read_bytes():
            raise RuntimeError('Prepared replay source changed; root must review concrete new source')
    if (out/'protocol.json').read_bytes() != (frozen/'protocol.json').read_bytes():
        raise RuntimeError('Replay protocol differs from prepared freeze')
    source_theta=Path(protocol['expected_source_theta']);theta_bytes=source_theta.read_bytes()
    write(out/'launch_once.json',dict(at=stamp(),pid=os.getpid(),stage='source_theta_frozen_before_replay',
        source_optimizer_success=True,source_theta=str(source_theta),bytes=len(theta_bytes),
        source_fit_count=fit.get('fit_count'),fit_phase=fit['phase'],
        labels_previously_seen=True,automatic_retry=False))
    with (out/'frozen_source_theta.npz').open('xb') as target:
        target.write(theta_bytes)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',PYTHONPATH=str(frozen),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        env.pop(key,None)
    stages=[]
    for module,name in [('scripts.encode_verified_RL_pairwise_round30','encoding'),
                        ('scripts.score_teacher_current92_replay_round30','scoring')]:
        with (out/(name+'.log')).open('x') as log:
            start=stamp()
            result=subprocess.run([sys.executable,'-m',module,'--output',str(out)],
                                  cwd=frozen,env=env,stdout=log,stderr=subprocess.STDOUT)
        stages.append(dict(stage=name,started_at=start,ended_at=stamp(),exit_code=result.returncode))
        if result.returncode:
            break
    write(out/'launch_terminal.json',dict(at=stamp(),pid=os.getpid(),stages=stages,
        completed=len(stages)==2 and all(s['exit_code']==0 for s in stages),
        automatic_retry=False,actor_API_VM_calls=0))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--run-reviewed',action='store_true')
    args=parser.parse_args()
    run_reviewed(args.output) if args.run_reviewed else prepare(args.output)


if __name__=='__main__':
    main()
