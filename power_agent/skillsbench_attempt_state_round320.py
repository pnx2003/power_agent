"""Keep an interrupted trial tied to the VM where it was actually launched."""
import json
from pathlib import Path

def retire_lost_attempt(row,root,session_id):
    previous=row.setdefault('attempts',[])
    if previous and previous[-1].get('valid'):return None
    local=Path(root)/'trials'/row['arm']/row['task']/f'attempt{len(previous)+1}'
    launch=local/'launch.json'
    if not launch.exists():return None
    started=json.loads(launch.read_text())
    if started['session_id']==session_id:return None
    outcome=dict(valid=False,reward=None,error='Previous attempt belongs to a lost VM; a replacement VM must launch a new attempt.',
        attempt_directory=str(local),process_exit='previous_vm_lost',test_summary=None,test_pass_fraction=None)
    (local/'lost_session_round320.json').write_text(json.dumps(dict(**outcome,
        previous_session_id=started['session_id'],replacement_session_id=session_id),indent=2)+'\n')
    previous.append(outcome)
    row['attempt_limit']=max(row.get('attempt_limit',2),len(previous)+1)
    return outcome
