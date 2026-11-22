"""Continue native-feedback qualification with reused remote evidence, no redraw."""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
ART = ROOT/'artifacts'
TAG = 'qwen35_native_feedback_screen_round215_20261017'
SOURCE = ART/('tb21_source_'+TAG)
sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts import probe_native_screen_feedback_transport_round214 as engine
from scripts.shared_endpoint_actor_reservations import acquire, release, snapshot
from scripts.tb21_grounded_repair_round73 import write
from scripts.sampling_confirmation_round171 import endpoints_ready

DEST = ART/'native_feedback_transport_round215_20261017'
REMOTE = 'http://109.22.128.148:18600/v1'


async def main():
    engine.load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    if DEST.exists():
        previous_state = json.loads((DEST/'state.json').read_text())
        assert previous_state['phase']=='waiting_endpoint' and previous_state['actual_new_model_calls']==0
        assert not (DEST/'physical_requests.jsonl').exists()
    DEST.mkdir(exist_ok=True)
    manifest = json.loads((ART/('tb21_manifest_'+TAG+'.json')).read_text())
    protocol = json.loads((ART/'native_feedback_protocol_round215_20261017/protocol.json').read_text())
    old_source = ART/'native_screen_feedback_transport_protocol_round214_20261017/source'
    for filename in ['native_screen_feedback_recipe_round210.py','code_recipe_sampling_round157.py','screen_feedback_signal_round167.py']:
        assert (SOURCE/'power_agent'/filename).read_bytes() == (old_source/filename).read_bytes()
    old = json.loads((ART/'native_screen_feedback_transport_round214_20261017/endpoint_qualification.json').read_text())[REMOTE]
    assert old['qualified'] and not old['offline'] and old['diagnostic_actor_released']
    assert old['signal_wire_densities_and_charge_consistent'] and engine.available(REMOTE)
    proof = {REMOTE: dict(old, reused_from='artifacts/native_screen_feedback_transport_round214_20261017/endpoint_qualification.json')}
    write(DEST/'endpoint_qualification.json', proof)
    costs = dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    reused = dict(requests=4,responses=4,known_input_tokens=285,known_output_tokens=2539)
    registration = dict(at=datetime.now(timezone.utc).isoformat(),
        reused_remote=reused, new_local_cases=4, new_reply_cap=4096,
        actual_new_model_calls=0, formal_reply_cap=80000,
        controlled_observations=True, environment_calls=0,
        continuation_policy='Prior214 remote qualification reused, not redrawn or charged twice. Continue local after206 local drains; complete215 full64 even if206 qualifies. Fixed before215 first formal call.',
        formal_protocol='artifacts/native_feedback_protocol_round215_20261017/protocol.json')
    if not (DEST/'registration.json').exists():
        write(DEST/'registration.json', registration)
    engine.DEST = DEST
    for endpoint in sorted({r['endpoint'] for r in manifest['rows']}):
        if endpoint in proof:
            continue
        claim = None
        while claim is None:
            write(DEST/'state.json',dict(at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
                phase='waiting_endpoint',endpoint=endpoint,new_costs=costs,reused_remote_costs=reused,
                actual_new_model_calls=costs['requests']))
            if engine.available(endpoint) and endpoints_ready(dict(rows=[dict(endpoint=endpoint)])).get(endpoint):
                claim = acquire(endpoint,1,TAG+'-transport','native-feedback-real-local-qualification')
            if claim is None:
                await asyncio.sleep(30)
        row = next(r for r in manifest['rows'] if r['endpoint']==endpoint and r['arm']==protocol['primary'])
        config = json.loads(Path(row['configuration']).read_text())
        try:
            records = await engine.qualify(endpoint,config,costs)
        except Exception as exc:
            write(DEST/'failure.json',dict(endpoint=endpoint,exception_type=type(exc).__name__,
                error=str(exc),new_costs=costs,unknown_usage_requests=costs['requests']-costs['responses']))
            raise
        finally:
            release(claim['token'])
        assert not any(r['token']==claim['token'] for r in snapshot()['reservations'])
        proof[endpoint] = dict(at=datetime.now(timezone.utc).isoformat(),qualified=True,offline=False,
            signal_wire_densities_and_charge_consistent=True,diagnostic_actor_released=True,
            cases=records,observations_are_controlled_fixtures=True,task_gain_proven=False)
        write(DEST/'endpoint_qualification.json',proof)
    write(DEST/'result.json',dict(at=datetime.now(timezone.utc).isoformat(),complete=True,
        all_endpoints_qualified=True,new_costs=costs,reused_remote_costs=reused,
        actual_new_model_calls=costs['requests'],formal_task_calls=0,environment_calls=0,task_gain_proven=False))
    write(DEST/'state.json',dict(phase='terminal',new_costs=costs,reused_remote_costs=reused))


if __name__=='__main__':
    asyncio.run(main())
