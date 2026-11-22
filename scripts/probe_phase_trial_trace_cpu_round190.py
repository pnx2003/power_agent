"""Exercise the real frozen trial driver's billed LLM class without a VM/model."""
import ast
import asyncio
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from dotenv import load_dotenv

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.phase_recipe_round188 import PhaseRecipeAgent, PhaseRecipeLLM
from scripts.phase_trial_trace_round190 import instrument_driver, audit_phase_trial

DEST = ROOT/'artifacts/phase_trial_trace_round190_20261016'


async def main():
    DEST.mkdir(exist_ok=True)
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    source = ROOT/'artifacts/tb21_source_qwen35_sampling_confirmation_round171_20261016/scripts/tb21_two_machine_round68.py'
    patched = instrument_driver(source.read_text())
    compile(patched, str(source), 'exec')
    tree = ast.parse(patched)
    trial = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name=='trial')
    billed = next(node for node in trial.body if isinstance(node, ast.ClassDef) and node.name=='BilledLLM')
    module = ast.Module(body=[billed], type_ignores=[])
    manifest = json.loads((ROOT/'artifacts/tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    row = next(row for row in manifest['rows'] if row['arm']=='code_recipe')
    config = json.loads(Path(row['configuration']).read_text())
    records = []
    for arm in ['phase_recipe', 'split_general_control']:
        directory = DEST/arm
        (directory/'agent').mkdir(parents=True, exist_ok=True)
        stats = dict(requests=0, responses=0, known_output_tokens=0, known_input_tokens=0, valid_output_responses=0)
        namespace = dict(TB21LocalSamplingAgent=SimpleNamespace(LLM_CLASS=PhaseRecipeLLM),
                         json=json, directory=directory, stats=stats)
        exec(compile(module, str(source), 'exec'), namespace)
        kwargs = dict(config['agent']['kwargs'])
        kwargs['experiment_arm'] = arm
        with patch.object(PhaseRecipeAgent, 'LLM_CLASS', namespace['BilledLLM']):
            agent = PhaseRecipeAgent(model_name=config['agent']['model_name'], logs_dir=directory/'agent', **kwargs)
        model = agent._llm
        thought = model.tokenizer.encode('Ready.', add_special_tokens=False).ids+[248069]
        answer = model.tokenizer.encode('{"analysis":"ready","plan":"finish","commands":[],"task_complete":true}', add_special_tokens=False).ids+[248046]
        pieces = iter([thought, answer])

        async def mock(request):
            payload = json.loads(request.content)
            ids = next(pieces)
            return httpx.Response(200, json=dict(meta_info=dict(prompt_tokens=len(payload['input_ids']),
                completion_tokens=len(ids), cached_tokens=0, finish_reason=dict(type='stop'),
                output_token_logprobs=[[math.log(.6),i,None] for i in ids],
                output_top_logprobs=[[[math.log(.6),i,None],[math.log(.36),(i+1001)%200000,None],
                                     [math.log(.04),(i+2003)%200000,None]] for i in ids])))

        hooks = model._client.event_hooks
        await model._client.aclose()
        async with httpx.AsyncClient(trust_env=False, transport=httpx.MockTransport(mock), event_hooks=hooks) as client:
            model._client = client
            response = await model.continue_action_response(prompt='Return the requested JSON without commands.',
                message_history=[], prefix_token_ids=[], prefix_proposal_logprobs=[], prefix_base_logprobs=[],
                max_new_tokens=80000, sampling_temperature=.6, seed=2026106101)
        sample = dict(event='sample', sample_id=1, completion_token_ids=response.completion_token_ids,
            base_logprobs=response.extra['dual_logprobs']['base_logprobs'],
            proposal_logprobs=response.extra['dual_logprobs']['proposal_logprobs'])
        sample_path = directory/'agent/cumulative_mcmc_events.jsonl'
        sample_path.write_text(json.dumps(sample)+'\n')
        audit = audit_phase_trial(directory, action_code=arm=='phase_recipe')
        assert audit['all_published_checks_consistent'] and audit['replies_checked']==1
        assert stats['requests']==stats['responses']==stats['valid_output_responses']==2
        assert stats['known_output_tokens']==model.returned_budget.used==len(thought)+len(answer)
        request_path = directory/'phase_recipe_requests_round190.jsonl'
        original = request_path.read_text()
        changed = [json.loads(line) for line in original.splitlines()]
        changed[1]['payload']['input_ids'] = changed[0]['payload']['input_ids']
        request_path.write_text(''.join(json.dumps(row)+'\n' for row in changed))
        rejected_prefix = not audit_phase_trial(directory, action_code=arm=='phase_recipe')['all_published_checks_consistent']
        request_path.write_text(original)
        changed_sample = copy.deepcopy(sample)
        changed_sample['proposal_logprobs'][-1] = 0.
        sample_path.write_text(json.dumps(changed_sample)+'\n')
        rejected_density = not audit_phase_trial(directory, action_code=arm=='phase_recipe')['all_published_checks_consistent']
        sample_path.write_text(json.dumps(sample)+'\n')
        assert rejected_prefix and rejected_density
        records.append(dict(arm=arm, original_driver_class_compiled=True, actual_http_hooks_passed=True,
            audit=audit, mock_http_costs=stats, charged_tokens=model.returned_budget.used,
            changed_prefix_rejected=rejected_prefix, changed_published_density_rejected=rejected_density))
    result = dict(at=datetime.now(timezone.utc).isoformat(), complete=True, records=records,
        actual_model_calls=0, formal_task_calls=0, environment_calls=0, task_gain_proven=False,
        scope='Actual frozen-driver BilledLLM extracted via AST and actual native LLM/HTTP hooks, with mock HTTP responses. Does not launch Trial, VM, verifier or model. Current confirmation source not modified.')
    (DEST/'cpu_result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))


if __name__=='__main__':
    asyncio.run(main())
