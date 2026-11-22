"""CPU-only exact full-vector readback on all registered available segments."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from scripts.full_vocab_next_token_math_round34 import full_metrics

DEFAULT=Path('/cpfs01/pnx/power_agent/artifacts/rl_full_vocab_next_token_diagnostic_midpoint_v2_round34_20261012/manifest.json')


def main(args):
    manifest=json.loads(args.manifest.read_text());directory=args.manifest.parent
    partition=json.loads(Path(manifest['tokenizer_ID_partition']).read_text())
    expected=[json.loads(line)for line in Path(manifest['public_inputs']).open()]
    for role in ('published_start','RL500'):
        report=json.loads((directory/(role+'_full_vocab_forward_manifest.json')).read_text())
        if report.get('phase')!='completed_one_role_full_vocab_registered_targets':
            raise RuntimeError('Actual model role is incomplete; keep unavailable results separate')
    def key(row):return(row['canonical_group'],row['fragment'],row['member'],row['record_index'])
    roles={role:{key(row):row for row in map(json.loads,(directory/(role+'_full_vocab_targets.jsonl')).open())}
        for role in ('published_start','RL500')}
    rows=[]
    for row in expected:
        common={k:row[k]for k in ('canonical_group','task','fragment','member','record_index')}
        for registered in row['registered_targets']:
            if not registered['available']:
                rows.append(dict(common,segment=registered['segment'],phase='unavailable_segment_no_substitution'));continue
            pair=[]
            for role in ('published_start','RL500'):
                actual=roles[role][key(row)]
                target=next(t for t in actual['targets']if t['segment']==registered['segment'])
                if target['target_position']!=registered['target_position']or target['observed_token_id']!=registered['observed_token_id']:
                    raise RuntimeError('Actual saved vector target differs from prospective registration')
                vector=np.load(target['raw_logits'],allow_pickle=False)
                if vector.dtype!=np.float32 or vector.shape!=(manifest['model_vocabulary_size'],):
                    raise RuntimeError('Expected complete saved FP32 raw vocabulary vector')
                pair.append(vector)
            metrics=full_metrics(*pair,registered['observed_token_id'],partition['nonoperative_ids'],
                {'im_end':248046,'endoftext':248044})
            rows.append(dict(common,segment=registered['segment'],phase='exact_full_vector_metrics',
                target_position=registered['target_position'],metrics=metrics))
    means={}
    for segment in manifest['registered_segments']:
        available=[r for r in rows if r['segment']==segment and r['phase']=='exact_full_vector_metrics']
        keys=['KL_initial_to_RL','KL_RL_to_initial','Jensen_Shannon','total_variation','entropy_initial','entropy_RL',
            'observed_token_probability_initial','observed_token_probability_RL','nonoperative_mass_initial','nonoperative_mass_RL']
        means[segment]=dict(original_task_count=len(available),unavailable_task_count=16-len(available),
            equal_original_task_mean={key:float(np.mean([r['metrics'][key]for r in available]))for key in keys},
            equal_original_task_special_probabilities={name:{role:float(np.mean([r['metrics']['special_token_probabilities'][name][role]for r in available]))
                for role in ('initial','RL')}for name in ('im_end','endoftext')})
    result=dict(at=datetime.now(timezone.utc).isoformat(),phase='completed_exact_full_vocab_CPU_metrics',
        registration=manifest['registration'],raw_logits_preserved=True,normalization_dtype='float64',
        all_vocabulary_size=manifest['model_vocabulary_size'],model_API_GPU_VM_fit_calls=0,
        rows=rows,segment_equal_task_means=means,
        scope='Numerical one-step checkpoint conditional law on fixed observed histories, not full trajectory KL, RL-only causal effect, historical masked q, current35B value or agent gain')
    path=directory/'exact_full_vocab_distribution_metrics.json'
    with path.open('x')as target:target.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(output=str(path),available=sum(r['phase']=='exact_full_vector_metrics'for r in rows),unavailable=sum(r['phase']!='exact_full_vector_metrics'for r in rows))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,default=DEFAULT)
    main(parser.parse_args())
