"""Run one reviewed same-slot arm once, or prepare without actor/VM calls."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

ROOT = Path('/cpfs01/pnx/power_agent')
SOURCE = ROOT / 'artifacts/shared_prefix_late_preaction_actor_source_round31_20261012'
sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
from scripts.late_preaction_fair_support_round31 import native_proof, validate_public_inputs, official_verifier_evidence
from scripts.shared_endpoint_actor_reservations import acquire, release
from power_agent.frozen_late_preaction_mh_round31 import FrozenLatePreActionMH
from dotenv import load_dotenv
from loguru import logger
from harbor.models.trial.config import TrialConfig
from harbor.trial.trial import Trial

MANIFEST = SOURCE / 'driver-manifest.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


async def run(args):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(key, None)
    logger.remove(); logger.disable('agentbay')
    manifest = json.loads(MANIFEST.read_text())
    item = next(r for r in manifest['trials'] if r['name'] == args.name)
    configuration, task, inputs = validate_public_inputs(manifest, item)
    config = TrialConfig.model_validate(configuration)
    canary = native_proof(manifest, configuration, launch=args.launch)
    selected = 'late_preaction_mh_once'
    preparation = dict(at=utc(), name=args.name, arm=selected, configuration=configuration,
        public_inputs=inputs, native_proof=canary, source_snapshot=str(SOURCE),
        actor_import_path=configuration['agent']['import_path'],
        model_calls=0, VM_calls=0, launch_requested=args.launch,
        slots=item['reserved_slots'], phase='prepared_without_actor')
    if not args.launch:
        from power_agent.reference_context import normalized
        logs = ROOT / 'artifacts/single_tail_q36_constructor_preflight_round26_20261012' / args.name / 'agent'
        logs.mkdir(parents=True, exist_ok=True)
        actor = FrozenLatePreActionMH(logs_dir=logs,
            model_name=configuration['agent']['model_name'], **configuration['agent']['kwargs'])
        try:
            if normalized(task.instruction) not in actor._experience_context.records:
                raise RuntimeError('Actual frozen native constructor did not index this public instruction')
            preparation['actual_constructor'] = dict(
                import_source=sys.modules[FrozenLatePreActionMH.__module__].__file__,
                original_public_instruction_indexed=True, sampling_mode=actor.sampling_mode,
                effective_mcmc_steps=actor._mcmc_steps,
                total_token_limit=actor.returned_budget.limit,
                meaningful_action_limit=actor._meaningful_action_limit,
                repeated_action_limit=actor.repeated_action_limit,
                protocol_seconds=actor._protocol_seconds,
                publication_reserve_seconds=actor._sampling_boundary_reserve_sec)
        finally:
            await actor._llm._client.aclose()
        print(json.dumps(preparation, indent=2)); return preparation
    directory = Path(config.trials_dir) / config.trial_name
    if directory.exists():
        raise RuntimeError('This arm/task namespace already exists; no automatic replay')
    if selected == 'late_preaction_mh_once':
        proof = json.loads(Path(manifest['scorer_service_manifest']).read_text())
        if proof.get('phase') != 'ready' or proof.get('physical_gpu') != 2 or proof.get('source_optimizer_success') is not True or not Path(configuration['agent']['kwargs']['scorer_socket']).exists():
            raise RuntimeError('Frozen encoder service parity/socket is not ready')
    claim = None
    while claim is None:
        claim = acquire(configuration['agent']['kwargs']['api_base'], item['reserved_slots'], args.name, 'late-preaction-fair-budget')
        if claim is None:
            await asyncio.sleep(180)
    trial = None
    summary = dict(preparation, phase='reservation_acquired', shared_reservation=claim,
                   model_calls=None, VM_calls=None, start_monotonic=time.monotonic())
    counters = dict(requests=0, responses=0, valid_usage_responses=0, missing_usage_responses=0,
                    known_input_tokens=0, known_output_tokens=0, known_cache_tokens=0)
    # Observational hooks on the actual native clients: raw usage includes losing
    # heads, partial continuations and logprob requests. No generation changes.
    class BillingSamplingLLM(FrozenLatePreActionMH.LLM_CLASS):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            async def request_hook(request):
                counters['requests'] += 1
                serial = counters['requests']
                request.extensions['single_tail_usage_request'] = (serial, time.monotonic())
                append(dict(event='request_started', request=serial, at=utc()))
            async def response_hook(response):
                await response.aread()
                serial, started = response.request.extensions['single_tail_usage_request']
                try:
                    body=response.json()
                    if isinstance(body,list) and len(body)==1:body=body[0]
                    usage=body.get('usage') if isinstance(body,dict) else None
                    meta=body.get('meta_info') if isinstance(body,dict) else None
                except (ValueError, AttributeError): usage,meta = None,None
                counters['responses'] += 1
                if isinstance(meta,dict):
                    reported_usage={key:meta[key] for key in ('prompt_tokens','completion_tokens','cached_tokens') if key in meta}
                    prompt=reported_usage.get('prompt_tokens');output=reported_usage.get('completion_tokens');cached=reported_usage.get('cached_tokens')
                    usage_source='sglang.meta_info'
                else:
                    reported_usage=usage
                    prompt=usage.get('prompt_tokens') if isinstance(usage,dict) else None
                    output=usage.get('completion_tokens') if isinstance(usage,dict) else None
                    cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens') if isinstance(usage,dict) else None
                    usage_source='openai.usage' if isinstance(usage,dict) else None
                def reported(value):return isinstance(value,int) and not isinstance(value,bool) and value>=0
                valid=all(reported(value) for value in (prompt,output,cached))
                counters['valid_usage_responses' if valid else 'missing_usage_responses']+=1
                for key,value in [('known_input_tokens',prompt),('known_output_tokens',output),('known_cache_tokens',cached)]:
                    if reported(value):counters[key]+=value
                append(dict(event='response_received', request=serial, status=response.status_code,
                            elapsed_seconds=time.monotonic()-started, raw_usage=reported_usage,usage_source=usage_source,
                            valid_reported_input_output_cache_usage=valid,at=utc()))
            self._client.event_hooks.setdefault('request', []).append(request_hook)
            self._client.event_hooks.setdefault('response', []).append(response_hook)
    def append(row):
        with (directory / 'single-tail-rpc-usage.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
    def save():
        (directory / 'single-tail-outcome.json').write_text(json.dumps(summary, indent=2, default=str)+'\n')
    FrozenLatePreActionMH.LLM_CLASS = BillingSamplingLLM
    try:
        # Recheck after waiting for shared slots, before creating any native VM.
        native_proof(manifest, configuration, launch=True)
        if directory.exists(): raise RuntimeError('Namespace was already claimed while waiting')
        trial = await Trial.create(config)
        trial.paths.trial_dir.joinpath('single-tail-config.json').write_text(json.dumps(configuration, indent=2)+'\n')
        summary.update(phase='native_trial_started', trial=str(directory)); save()
        print('LATE_PREACTION_START', args.name, flush=True)
        try:
            result = await trial.run()
        finally:
            result = trial.result
            actor = trial.agent
            summary.update(phase='native_trial_finalized', raw_reward=(result.verifier_result.rewards.get('reward')
                if result.verifier_result else None), original_exception=(result.exception_info.model_dump(mode='json')
                if result.exception_info else None), paid_actor_record=dict(actor.prototype_record, late_preaction=dict(opportunity_consumed=actor._late_consumed, attempts=actor._action_attempts, accepted=actor._action_accepts, proposal_invalid=actor._action_invalid, proposal_timeouts=actor._action_timeouts, frozen_domain=actor._action_domain_limit, returned_output_tokens=actor.returned_budget.used, generation_ledger=actor._decode_ledger.summary(), local_scorer_seconds=actor._late_score_seconds, encoder_responses=actor._late_encoder_results)),
                actor_context=(result.agent_result.model_dump(mode='json') if result.agent_result else None),
                actual_rpc_usage=counters, requests_without_retained_response=counters['requests']-counters['responses'],
                model_VM_USD=None, USD_scope='Provider/VM USD unknown; never inferred zero from zero tokens',
                finished_at=utc(), elapsed_seconds=time.monotonic()-summary['start_monotonic'])
            evidence = official_verifier_evidence(directory)
            summary['official_execution'] = evidence
            scorer_error=actor._late_scorer_error
            summary['scorer_service_infrastructure_error']=scorer_error
            summary['effective_official_reward'] = summary['raw_reward'] if evidence['valid'] and not scorer_error else None
            complete=counters['requests']==counters['responses']==counters['valid_usage_responses']
            summary['actual_rpc_usage']=dict(counters,complete_reported_usage=complete,
                known_subtotals_only=not complete,
                input_tokens=counters['known_input_tokens'] if complete else None,
                output_tokens=counters['known_output_tokens'] if complete else None,
                cache_tokens=counters['known_cache_tokens'] if complete else None)
            summary['outcome_classification']=('scorer_service_or_transport_infrastructure_invalid_raw_reward_retained'
                if scorer_error else 'actual_original_official_task_outcome' if evidence['valid'] else 'original_verifier_or_setup_infrastructure_invalid')
            log = trial.paths.trial_dir / 'trial.log'
            summary['native_session_deleted_log_evidence'] = log.exists() and '[agentbay] session deleted' in log.read_text(errors='replace')
            summary['cleanup_complete'] = summary['native_session_deleted_log_evidence']
            ledger=Path(manifest['scorer_request_ledger'])
            scorer_rows=[json.loads(line) for line in ledger.read_text().splitlines()
                         if line.strip() and json.loads(line).get('request_id')==str(trial.paths.agent_dir)] if ledger.exists() else []
            summary['frozen_encoder_billing']=dict(request_ledger=str(ledger),request_id=str(trial.paths.agent_dir),
                observed_requests=scorer_rows,known_encoder_seconds=sum(r.get('encoder_seconds',0) for r in scorer_rows),
                late_or_cancelled_service_requests_may_append=True,USD=None,
                scope='Service ledger remains authoritative for late/cancelled requests; initial load and queue time separate from actor RPC tokens')
            summary['original_source_contract'] = 'Original frozen Q36 guide/backend; same two native HostConfig profiles, one serial model request slot; one fourth preaction MH proposal, kappa1; all output<=8192, same absolute510+90' 
            save()
        print('LATE_PREACTION_END', json.dumps(dict(name=args.name, raw_reward=summary['raw_reward'],
              effective_reward=summary['effective_official_reward'], cleanup=summary['cleanup_complete'],
              outcome=str(directory / 'single-tail-outcome.json'))), flush=True)
        return summary
    finally:
        # Trial.run owns the actual native finalization, including errors.
        # Keep reservations for a still-existing VM if deletion was not proved.
        if trial is None or summary.get('cleanup_complete') is True:
            release(claim['token'], reason='single_tail_actual_trial_finalized_and_native_cleanup_verified')
        elif trial is not None:
            summary['reservation_release_blocked'] = 'Native deletion not proved; reservation owner remains this process until exit; retain failure for explicit audit'
            save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--launch', action='store_true', help='Only after root reviews concrete prepared configuration and authorizes actor launch')
    asyncio.run(run(parser.parse_args()))
