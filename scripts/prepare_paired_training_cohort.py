"""Freeze public-source training and heldout groups before actor outcomes."""
from datetime import datetime,timezone
import json
from pathlib import Path
from power_agent.reference_context import normalized


def main():
    source=Path('artifacts/tmax_executable_cohort16_source_20261011.json')
    provenance=json.loads(source.read_text())
    task_root=Path('data/tmax_executable_cohort16_tasks_20261011')
    ordered=sorted(provenance['tasks'],key=lambda r:r['name'])
    groups={};rows=[]
    for index,row in enumerate(ordered):
        instruction=normalized((task_root/row['name']/'instruction.md').read_text())
        if instruction not in groups:
            groups[instruction]=dict(index=len(groups),split='training' if index<8 else 'heldout')
        group=groups[instruction]
        overlap=bool(row['exact_tb21_instruction_overlap'] or row['contained_tb21_instruction_overlap'])
        rows.append(dict(task=row['name'],task_path=row['path'],
            public_instruction_group=group['index'],split=group['split'],
            fit_allowed=group['split']=='training' and not overlap,
            exact_or_contained_tb89_overlap=overlap,
            original_actor_seconds=row['official_agent_sec'],
            original_verifier_seconds=row['official_verifier_sec'],
            original_environment_resources=json.loads('{}'),
            actor_labels_observed=False,native_environment_usable=False))
    # Grouping is instruction-only; duplicated instructions never cross splits.
    train={r['public_instruction_group'] for r in rows if r['split']=='training'}
    heldout={r['public_instruction_group'] for r in rows if r['split']=='heldout'}
    assert not train&heldout
    report=dict(at=datetime.now(timezone.utc).isoformat(),source=str(source),
        candidate_selection=provenance['candidate_selection'],
        split_rule='First eight lexicographic task names training, remaining eight heldout; exact normalized-instruction duplicates inherit their first occurrence split, before any actor/verifier outcome.',
        model_policy_scope='Separate frozen guide continuation targets for Qwen3.6 and Qwen3.5; do not pool them as one Q or transfer resource limits silently.',
        group_weights='Fixed equal public-instruction group weight, then equal predeclared pair weight within group. All planned pairs retained, including equal labels and missing labels; do not normalize a group by only its mixed outcomes.',
        label_target='T=R_Y-R_X from both stopped actors followed by original verifier, identical actual checkpoint/context and declared remaining continuation resource.',
        learning_rule='Supervised paired logistic ranking objective on training groups only. No actor RL. Frozen heldout scorer, one predeclared action boundary followed by guide. Current dataset has no valid completed fitting pair.',
        cost_scope='Shared paid proposal/score resources must be reflected in the target; independent full branch budgets are mechanism labels only. Charge collection/auxiliary fit separately and actor deployment costs to comparison.',
        decontamination_scope=provenance['decontamination_scope'],
        source_tasks=len(rows),instruction_groups=len(groups),
        training_groups=len(train),heldout_groups=len(heldout),rows=rows,
        actor_calls_started_by_this_script=0,head_fitted=False,
        original_tb_and_skills_queues_modified=False,
        next_step='Native environment and fork canaries before external actor calls; no actor or fit is authorized by a metadata flag alone.')
    # Resource values come from original public task.toml, not a guessed uniform
    # profile; all first sixteen happen to have a 600-second actor deadline.
    import tomllib
    for row in rows:
        cfg=tomllib.loads((Path(row['task_path'])/'task.toml').read_text())
        row['original_environment_resources']={k:cfg['environment'].get(k) for k in ('cpus','memory_mb','storage_mb','allow_internet')}
    out=Path('artifacts/paired_training_cohort16_protocol_20261011.json')
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))


if __name__=='__main__':main()
