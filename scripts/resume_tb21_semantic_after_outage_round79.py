"""Preserve the failed qualification; adopt the still-live local driver."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import tb21_semantic_repair_round78 as experiment
from scripts.shared_endpoint_actor_reservations import process_live


def main():
    manifest=json.loads(experiment.MANIFEST.read_text())
    state=json.loads(experiment.STATE.read_text())
    if process_live(state['pid']):raise RuntimeError('Original coordinator is live')
    if state['phase']!='qualification_infrastructure_failure':raise RuntimeError('Inspect the actual stopping condition before refill')
    changes=[]
    for row in manifest['rows']:
        if row['stage']!='qualification':continue
        path=Path(row['outcome']);outcome=json.loads(path.read_text())if path.exists()else{}
        if outcome.get('phase')!='terminal':continue
        exception=outcome.get('original_exception')or{}
        if not(outcome.get('raw_reward')is None and 'ConnectError'in exception.get('exception_traceback','')):continue
        old_name=row['name'];old_outcome=row['outcome'];name=old_name+'_endpoint_refill1'
        config=json.loads(Path(row['configuration']).read_text())
        config['trial_name']=name;config['agent']['concurrency_group']=name
        configuration=Path(row['configuration']).with_name(name+'.json')
        configuration.write_text(json.dumps(config,indent=2)+'\n')
        row.update(name=name,configuration=str(configuration),outcome=str(path.parent.with_name(name)/'outcome.json'),
            phase='registered',unscored_endpoint_failed_attempt=old_outcome)
        changes.append(dict(old_name=old_name,new_name=name,original_attempt=old_outcome,
            reason='Remote inference connection refused; no verifier reward; source/policy/seed/task unchanged.'))
    if not changes:raise RuntimeError('No proved unscored connection failure to refill')
    parent=experiment.MANIFEST.with_name(experiment.MANIFEST.stem+'_endpoint_failure_parent.json')
    parent.write_text(experiment.MANIFEST.read_text())
    backup=experiment.STATE.with_name(experiment.STATE.stem+'_endpoint_failure_parent.json')
    backup.write_text(experiment.STATE.read_text())
    manifest.update(infrastructure_refills=changes)
    experiment.MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
    experiment.configure()
    experiment.controller.schedule(resume=True)


if __name__=='__main__':main()
