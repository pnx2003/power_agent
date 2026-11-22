"""Correct derived scores from audited executed verifier timeouts; keep raw outcomes."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.run_terminal_research_round335 import valid_outcome

R=ROOT/'artifacts/progress_exploration_round355_20261025'


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def migrate():
    audit=json.loads((R/'verifier_timeout_audit_round372.json').read_text())
    changes=[]
    for entry in audit['jobs']:
        campaign=ROOT/'artifacts'/entry['campaign']
        folder=campaign/'jobs'/entry['job']
        path=folder/'terminal_scores.json'
        cache=json.loads(path.read_text())
        original=json.loads(path.read_text())
        target=campaign/'official_scoring_round372/jobs'/entry['job']
        target.mkdir(parents=True,exist_ok=True)
        backup=target/'previous_terminal_scores.json'
        if not backup.exists():shutil.copy2(path,backup)
        notes=dict(cache.get('score_notes',{}))
        corrected=[]
        for timeout in entry['timeouts']:
            if not timeout['tests_started']:continue
            task=timeout['task'];selected=valid_outcome(Path(timeout['path']))
            assert selected is not None and selected.get('scoring_revision') and selected['raw_reward']==0
            previous_path=cache.get('selected_outcomes',{}).get(task)
            costs=cache.get('valid_rollout_costs')
            if costs is not None and previous_path!=timeout['path']:
                previous=json.loads(Path(previous_path).read_text()) if previous_path else {}
                for key in costs:
                    costs[key]+=selected.get('physical_RPC',{}).get(key,0)-previous.get('physical_RPC',{}).get(key,0)
            cache['scores'][task]=0.
            cache.setdefault('selected_outcomes',{})[task]=timeout['path']
            notes[task]=dict(recorded_raw_reward=None,basis=selected['scoring_basis'])
            corrected.append(dict(task=task,previous=original['scores'].get(task),official=0.,
                                  selected_first_timeout=timeout['path']))
        cache.update(at=datetime.now(timezone.utc).isoformat(),passed=sum(v==1 for v in cache['scores'].values()),
            valid=len(cache['scores']),score_notes=notes,scoring_revision='official_runtime_timeouts_round372',
            raw_outcomes_unchanged=True,previous_cache=str(backup))
        canonical=target/'terminal_scores.json'
        write(canonical,cache)
        write(path,cache)
        if campaign!=R:
            write(folder/'official_score_source_round372.json',dict(path=str(canonical),
                scoring_revision='official_runtime_timeouts_round372',source_outcomes_unchanged=True))
        changes.append(dict(campaign=campaign.name,job=entry['job'],valid=cache['valid'],passed=cache['passed'],
                            canonical=str(canonical),corrections=corrected))
    result=dict(at=datetime.now(timezone.utc).isoformat(),changes=changes,raw_outcomes_unchanged=True,
        policy='First resource-verified completed official verifier execution, including execution timeout0. Setup/transport failures remain unknown.')
    write(R/'official_scoring_migration_round372.json',result)
    print(json.dumps(dict(jobs=len(changes),corrected_tasks=sum(len(c['corrections']) for c in changes),
        changed_pass_totals=[c for c in changes if any(x['previous']==1 for x in c['corrections'])])))


if __name__=='__main__':
    migrate()
