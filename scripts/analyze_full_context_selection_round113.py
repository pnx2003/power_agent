"""Wait for the registered context sensitivity check, then compare selections."""
import json
from pathlib import Path
import sys
import time

from sklearn.metrics import roc_auc_score

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.summarize_historical_validation_round112 import paired_summary
BASE=ROOT/'artifacts/historical_selection_round108_20261015'
OUT=ROOT/'artifacts/full_context_selection_round113_20261015'


def main():
    expected=json.loads((OUT/'protocol.json').read_text())['expected_new_scores']
    while True:
        records={f.stem:json.loads(f.read_text()) for f in (OUT/'scores').glob('*.json')}
        if len(records)==expected and all(r.get('phase')=='complete' for r in records.values()):break
        runner=json.loads((OUT/'runner.json').read_text());p=Path(f"/proc/{runner['pid']}/stat")
        if not p.exists() or p.read_text().rsplit(')',1)[1].split()[0]=='Z':
            raise RuntimeError('Registered context check ended incomplete; preserve observed results.')
        time.sleep(5)
    old={f.stem:json.loads(f.read_text()) for f in (BASE/'scores/point_direct').glob('*.json')}
    scores={k:r['score'] for k,r in old.items()};scores.update({k:r['score'] for k,r in records.items()})
    labels={r['candidate_id']:r for r in json.loads((BASE/'analysis_labels.json').read_text())['records']}
    pairs=json.loads((BASE/'analysis_pairs.json').read_text())['pairs']
    result=dict(recomputed_scores=len(records),reused_scores=len(scores)-len(records),
                context_cap=240000,still_truncated=sum(r['trace_truncated'] for r in records.values()),
                AUC=float(roc_auc_score([labels[k]['reward'] for k in scores],[scores[k] for k in scores])),
                actual_new_input_tokens=sum(r['prompt_tokens'] for r in records.values()),
                actual_new_output_tokens=sum(r['completion_tokens'] for r in records.values()),
                cohorts={},changed_pair_selections=[])
    for cohort in ['r90','r95']:
        cohort_rows=[p for p in pairs if p['cohort']==cohort]
        selected=[];bases=[]
        for p in cohort_rows:
            b,m=p['base'],p['method'];chosen=m if scores[m]>scores[b] else b
            previous=m if old[m]['score']>old[b]['score'] else b
            selected.append(labels[chosen]['reward']);bases.append(labels[b]['reward'])
            if chosen!=previous:result['changed_pair_selections'].append(dict(task=p['task'],cohort=cohort,
                old_reward=labels[previous]['reward'],expanded_reward=labels[chosen]['reward']))
        result['cohorts'][cohort]=paired_summary(selected,bases)
    (OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
