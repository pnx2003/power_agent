"""Fixed real-service qualification after an endpoint's current study drains."""
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys

import httpx
from dotenv import load_dotenv

os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
ROOT = Path('/cpfs01/pnx/power_agent')
ART = ROOT/'artifacts'
TAG = 'native_screen_feedback_transport_round214_20261017'
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.native_screen_feedback_recipe_round210 import NativeScreenFeedbackAgent as ScreenFeedbackRecipeAgent, native_feedback_profile
from power_agent.code_recipe_sampling_round157 import retained_mass
from scripts.shared_endpoint_actor_reservations import acquire, release, process_live
from scripts.tb21_grounded_repair_round73 import write
PREVIOUS = 'qwen35_screen_feedback_screen_round206_20261017'
from scripts.sampling_confirmation_round171 import endpoints_ready

DEST = ART/'native_screen_feedback_transport_round214_20261017'
PROOF = DEST/'endpoint_qualification.json'
OBSERVATIONS = [
    'Current Terminal Screen:\nroot@vm:/app#\n\nNew Terminal Output:\nroot@vm:/app#\n',
    'Previous response had parsing errors:\nERROR: No valid JSON found in response',
    'Current Terminal Screen:\nValueError: diagnostic tool failure\nroot@vm:/app#\n\nNew Terminal Output:\nroot@vm:/app#\n',
    'Current Terminal Screen:\nValueError: diagnostic tool failure\nroot@vm:/app# echo success\nsuccess\nroot@vm:/app#\n\nNew Terminal Output:\nroot@vm:/app#\n',
]


def available(endpoint):
    q = json.loads((ART/('tb21_queue_'+PREVIOUS+'.json')).read_text())
    a = json.loads((ART/('tb21_analysis_'+PREVIOUS+'.json')).read_text())
    audit = json.loads((ART/('sampling_mechanism_audit_'+PREVIOUS+'.json')).read_text())
    rows = [r for r in q['rows'] if r['endpoint'] == endpoint]
    outcomes = {(r['task'], r['arm']): r for r in a['records']}
    checked = {(r['task'], r['arm']): r['all_checked_consistent'] is True for r in audit['static_records']}
    checked.update({(r['task'], r['arm']): r['all_published_checks_consistent'] is True
                    for r in audit['phase_records']})
    return bool(rows) and all(r['phase'] == 'driver_terminal' and not process_live(r.get('pid'))
        and outcomes[(r['task'], r['arm'])]['resources'] and outcomes[(r['task'], r['arm'])]['cleanup']
        and outcomes[(r['task'], r['arm'])]['phase'] == 'terminal'
        and checked.get((r['task'], r['arm'])) is True for r in rows)


async def qualify(endpoint, config, costs):
    kwargs = dict(config['agent']['kwargs'], experiment_arm='native_screen_feedback_recipe', api_base=endpoint)
    agent = ScreenFeedbackRecipeAgent(model_name=config['agent']['model_name'], logs_dir=DEST, **kwargs)
    model = agent._llm
    await model._client.aclose()
    records, wire = [], []
    original = model._post_generate

    async def observed(payload):
        serial = costs['requests']+1
        costs['requests'] += 1
        request = dict(endpoint=endpoint, serial=serial, at=datetime.now(timezone.utc).isoformat(), payload=payload)
        with (DEST/'physical_requests.jsonl').open('a') as f:
            f.write(json.dumps(request)+'\n')
        result = await original(payload)
        meta = result['meta_info']
        costs['responses'] += 1
        costs['known_input_tokens'] += meta.get('prompt_tokens', 0)
        costs['known_output_tokens'] += meta.get('completion_tokens', 0)
        wire.append(dict(payload=payload, response=result))
        with (DEST/'physical_responses.jsonl').open('a') as f:
            f.write(json.dumps(dict(endpoint=endpoint, serial=serial, response=result))+'\n')
        return result

    model._post_generate = observed
    async with httpx.AsyncClient(trust_env=False, timeout=900.) as client:
        model._client = client
        for index, observation in enumerate(OBSERVATIONS):
            _, recovery, _ = agent.screen_feedback_signal.update(observation)
            params = native_feedback_profile(recovery)
            assert recovery == (False, True, True, False)[index]
            model.enable_code_recipe = recovery
            model.recipe_parameters = {k:params[k]for k in ['temperature','presence_penalty']}
            model.proposal_temperature = params['temperature']
            before = model.returned_budget.used
            start = len(wire)
            response = await model.continue_action_response(
                prompt='Transport diagnostic only. No commands will be executed. Briefly consider the supplied public observation, then return JSON with analysis, plan, commands=[] and task_complete=false.\n'+observation,
                message_history=[], prefix_token_ids=[], prefix_base_logprobs=[], prefix_proposal_logprobs=[],
                max_new_tokens=4096, sampling_temperature=params['temperature'], seed=2026106101)
            calls = wire[start:]
            assert len(calls) == 1
            call = calls[0]
            actual = call['payload']['sampling_params']
            assert all(actual[k] == v for k, v in params.items())
            assert actual['top_p'] == (.95 if recovery else 1.)
            assert actual['top_k'] == (20 if recovery else -1)
            assert actual['max_new_tokens'] == 4096 and actual['sampling_seed'] is None
            raw = call['response']['meta_info']['output_token_logprobs']
            top = call['response']['meta_info']['output_top_logprobs']
            assert len(raw) == len(top)
            ids, q = [], []
            for sampled, entries in zip(raw, top):
                mass, count = retained_mass(entries) if recovery else (1.,None)
                if recovery:
                    assert sampled[1] in {e[1] for e in entries[:count]}
                ids.append(sampled[1])
                q.append(sampled[0]-math.log(mass))
            dual = response.extra['dual_logprobs']
            assert ids == response.completion_token_ids
            for key in ['base_logprobs', 'proposal_logprobs']:
                assert len(dual[key]) == len(q)
                assert all(math.isclose(a, b, abs_tol=1e-10) for a, b in zip(dual[key], q))
            assert model.returned_budget.used-before == len(ids)
            records.append(dict(case=index, supplied_public_observation=observation, parameters=params,
                recovery=recovery, generation_status=response.extra['generation_status'],
                returned_tokens=len(ids), all_wire_density_and_charge_checks_consistent=True))
    return records


async def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    DEST.mkdir(exist_ok=False)
    frozen=ART/'native_screen_feedback_transport_protocol_round214_20261017/source'
    for relative in ['power_agent/native_screen_feedback_recipe_round210.py','power_agent/code_recipe_sampling_round157.py','power_agent/screen_feedback_signal_round167.py']:
        assert (ROOT/relative).read_bytes()==(frozen/Path(relative).name).read_bytes()
    manifest = json.loads((ART/('tb21_manifest_'+PREVIOUS+'.json')).read_text())
    costs = dict(requests=0, responses=0, known_input_tokens=0, known_output_tokens=0)
    proof = {}
    write(DEST/'registration.json', dict(at=datetime.now(timezone.utc).isoformat(), observations=OBSERVATIONS,
        calls_per_endpoint=4, reply_cap_per_diagnostic=4096, formal_reply_cap_unchanged=80000,
        actual_model_calls=0, observations_are_controlled_fixtures=True, environment_calls=0,
        formal_tasks_registered=0,formal_task_calls=0,
        admission='Each206 endpoint fully ended/resources cleaned/mechanism audited; at most1 diagnostic actor, no new formal tasks. Mechanical qualification may run before the full206 cohort ends; stop if206 advances.',
        qualification='All fixed cases returned and same-forward IDs/densities/charge checked. Length-capped diagnostic reply is allowed and retained; not task completion.',
        scope='Real profiles and deterministic public signal only; full proposal/parser/transition/context chain separately CPU-qualified. No true tool transition or task-gain claim.'))
    for endpoint in sorted({r['endpoint'] for r in manifest['rows']}, key=lambda e: '127.0.0.1' in e):
        claim = None
        while claim is None:
            prior=json.loads((ART/('tb21_analysis_'+PREVIOUS+'.json')).read_text())
            if prior['selection']['status']=='invariant_candidate':
                write(DEST/'state.json',dict(phase='not_needed_current_candidate_advanced',costs=costs,actual_model_calls=costs['requests']))
                return
            write(DEST/'state.json', dict(at=datetime.now(timezone.utc).isoformat(), phase='waiting_endpoint',
                endpoint=endpoint, pid=os.getpid(), actual_model_calls=costs['requests'], costs=costs))
            if available(endpoint) and endpoints_ready(dict(rows=[dict(endpoint=endpoint)])).get(endpoint):
                claim = acquire(endpoint, 1, TAG+'-transport', 'screen-feedback-real-qualification')
            if claim is None:
                await asyncio.sleep(30)
        row = next(r for r in manifest['rows'] if r['endpoint'] == endpoint and r['arm'] == 'screen_feedback_recipe')
        config = json.loads(Path(row['configuration']).read_text())
        try:
            records = await qualify(endpoint, config, costs)
        except Exception as exc:
            write(DEST/'failure.json', dict(endpoint=endpoint, exception_type=type(exc).__name__,
                error=str(exc), costs=costs, unknown_usage_requests=costs['requests']-costs['responses']))
            raise
        finally:
            release(claim)
        proof[endpoint] = dict(at=datetime.now(timezone.utc).isoformat(), qualified=True, offline=False,
            signal_wire_densities_and_charge_consistent=True, diagnostic_actor_released=True,
            cases=records, observations_are_controlled_fixtures=True, task_gain_proven=False)
        write(PROOF, proof)
    write(DEST/'result.json', dict(at=datetime.now(timezone.utc).isoformat(), complete=True,
        all_endpoints_qualified=True, costs=costs, actual_model_calls=costs['requests'],
        no_formal_controller_or_tasks_created=True,
        formal_task_calls=0, environment_calls=0, task_gain_proven=False))
    write(DEST/'state.json', dict(phase='terminal', costs=costs, actual_model_calls=costs['requests']))


if __name__ == '__main__':
    asyncio.run(main())
