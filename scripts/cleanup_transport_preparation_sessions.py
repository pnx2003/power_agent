"""Delete only sessions owned by the archived, stopped preparation attempts."""
import json
from pathlib import Path
import re
from datetime import datetime, timezone

from agentbay import AgentBay
from agentbay._sync.session import Session
from scripts.run_tb21_v79_sampling import alive

ROOT=Path('/cpfs01/pnx/power_agent')


def sessions(job):
    return {match for path in Path(job).glob('*/trial.log')
            for match in re.findall(r'\[agentbay\] session=([^\s]+)',path.read_text())}


def main():
    m=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    live={sid for cell in m['cells'] if alive(cell.get('pid')) for sid in sessions(cell['job'])}
    archived=[a for c in m['cells'] for a in c.get('previous_transport_attempts',[])]
    assert all(not alive(a.get('pid')) for a in archived)
    owned={sid for a in archived for sid in sessions(a['job'])}
    assert not owned.intersection(live)
    client=AgentBay();rows=[]
    for sid in sorted(owned):
        # The installed GetSession endpoint does not retrieve these owned
        # sessions. DeleteSession only needs the archived session ID.
        result=client.delete(Session(client,sid))
        message=(result.error_message or '').lower()
        rows.append(dict(session_id=sid,deleted=result.success,
            already_absent=bool('not found' in message or 'not exist' in message
                                or 'no alive session found' in message)))
    out=dict(at=datetime.now(timezone.utc).isoformat(),archived_attempts=len(archived),
        confirmed_owned_sessions=len(owned),rows=rows)
    path=ROOT/'artifacts/transport_preparation_session_cleanup_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(owned=len(owned),deleted=sum(r.get('deleted',False) for r in rows))))


if __name__=='__main__':main()
