"""Read-only overview of the six autonomous round628 continuation queues."""
import json
from pathlib import Path
import time

R = Path('/cpfs01/pnx/power_agent')
D = R/'artifacts/independent_resume_round629_20261122'


def report():
    registration = json.loads((D/'registration.json').read_text())
    nodes = []
    new = 0
    for node in registration['nodes']:
        folder = D/'nodes'/node
        queue = json.loads((folder/'queue.json').read_text())
        path = folder/'status.json'
        status = json.loads(path.read_text()) if path.exists() else {}
        initial = sum(j['initial_completed'] for j in queue['jobs'])
        completed = status.get('completed_tasks',initial)
        new += completed-initial
        nodes.append(dict(node=node,host=status.get('host'),
            last_update_seconds_ago=round(time.time()-status['at'],1) if status else None,
            occupied_slots=status.get('occupied_slots',0),completed=completed,
            planned=sum(j['planned'] for j in queue['jobs']),new_completed=completed-initial,
            model_ready=status.get('model_ready'),audio_ready=status.get('audio_ready'),
            running_jobs=len(status.get('active',{})),deadline_epoch=status.get('deadline_epoch'),
            finished=(folder/'finished.json').exists()))
    return dict(at=time.time(),completed=registration['initial_completed']+new,
        planned=registration['total_tasks'],preserved=registration['initial_completed'],
        new_completed=new,nodes=nodes)


if __name__ == '__main__':
    print(json.dumps(report(),indent=2))
