"""Audit public teacher supervision without treating process ratings as on-policy Q."""
import json
from collections import Counter
from datetime import datetime,timezone
import re
from scripts.run_research_expanded_boundary import ROOT


def main():
    sample=json.loads((ROOT/'artifacts/public_reagent_rrm_sample_20261011.json').read_text())
    scores=[];roles=Counter();actual_roles=Counter();parsed=0;records=[]
    for page in sample['pages']:
        for row in page['rows']:
            conversations=row['row']['conversations'];roles.update(m['from'] for m in conversations)
            human=conversations[0]['value'];teacher=conversations[1]['value']
            values=re.findall(r'<score>\s*([0-9.]+)\s*</score>',teacher)
            score=float(values[-1]) if values else None
            if score is not None:scores.append(score)
            actual=human.rsplit("Agent's response:",1)[-1].split('Please evaluate the agent',1)[0].strip()
            try:
                trajectory=json.loads(actual)
                if isinstance(trajectory,list):
                    parsed+=1;actual_roles.update(turn.get('from','missing') for turn in trajectory)
            except json.JSONDecodeError:trajectory=None
            records.append(dict(row_index=row['row_idx'],teacher_score=score,
                has_teacher_critique='<critique>' in teacher,has_teacher_reasoning='<think>' in teacher,
                human_chars=len(human),teacher_chars=len(teacher),
                actual_trajectory_json_parsed=isinstance(trajectory,list),
                actual_trajectory_turns=len(trajectory) if isinstance(trajectory,list) else None))
    out=dict(at=datetime.now(timezone.utc).isoformat(),dataset=sample['dataset'],total_rows=sample['pages'][0]['total_rows'],sampled_rows=len(records),
        schema=['conversations'],sample_offsets=[page['offset'] for page in sample['pages']],conversation_roles=dict(roles),
        parsed_actual_trajectories=parsed,actual_trajectory_roles=dict(actual_roles),records=records,
        teacher_score_histogram=dict(Counter(str(score) for score in scores)),
        observed_behavior_likelihood_field=False,observed_explicit_environment_state_field=False,
        observed_separately_verified_terminal_reward_field=False,observed_matched_continuation_Q_label_field=False,
        usable_signal='Supervised teacher reasoning/critique and whole-trajectory process-quality ratings.',
        limitation='Convenience64-row schema sample, not full-dataset audit. Process ratings are not identified continuation success probabilities; actor/Q labels and behavior probabilities are not separately present in the sampled schema. No training or exact importance weighting performed.',
        source='https://huggingface.co/datasets/bunny127/Reagent-RRM-SFT-28K')
    path=ROOT/'artifacts/public_reagent_rrm_supervision_audit_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='records'}))


if __name__=='__main__':main()
