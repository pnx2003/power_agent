"""Executed independent repairs with identical 128-token action prefixes."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
from power_agent.semantic_repair_sampling_round77 import SemanticRepairLLM, VerifiedRecoveryMemory
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from research.sampling.power_sampling import _Usage
from scripts.shared_endpoint_actor_reservations import acquire, release


async def main(args):
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(key, None)
    output = Path(args.output)
    model = SemanticRepairLLM(model_name='Qwen/Qwen3.6-35B-A3B', api_base=args.api,
        tokenizer_path='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B', alpha=1., proposal_temperature=1.,
        mcmc_steps=0, block_count=1, max_tokens=1024, request_timeout_sec=180.,
        direct_action_mode=True, action_prefill_mode=True, local_prefix_tokens=0,
        local_selection_seed=20261080, bounded_thought_tokens=256, repair_mode='q0mh')
    model.configure_experience('', 1., 1.)
    model.returned_budget = ReturnedTokenBudget(4096)
    memory = VerifiedRecoveryMemory(ROOT/'artifacts/verified_public_recovery_memory_round77_20261013.json')
    usage = _Usage()
    metas = []
    claim = None
    checks = []

    async def response(resp):
        await resp.aread()
        metas.append(resp.json()['meta_info'])

    model._client.event_hooks['response'] = [response]
    try:
        with tempfile.TemporaryDirectory(prefix='repair-observability-') as tmp:
            file = Path(tmp)/'worker.py'
            padding = ''.join(f'# Existing explanatory line {i}: preserve the public interface.\n' for i in range(32))
            scenarios = [
                ('type_value', 'def transform(value, scale):\n    return value * scale\nprint(transform(7))\n',
                    'def transform(value, scale):\n    return value * scale\nprint(transform(7, 2))\n'),
                ('syntax', 'if True\n    print("READY")\n', 'if True:\n    print("READY")\n'),
                ('missing_module', 'import absent_observability_dependency\nprint("READY")\n', 'print("READY")\n'),
            ]
            for name, broken, repaired in scenarios:
                file.write_text(padding + broken)
                before = subprocess.run([sys.executable, str(file)], capture_output=True, text=True)
                assert before.returncode != 0
                actions, fragments, outcomes = [], [], []
                for code in (repaired, broken):
                    action = "cat << 'PYEOF' > " + str(file) + '\n' + padding + code + 'PYEOF\npython3 ' + str(file) + '\n'
                    executed = subprocess.run(action, shell=True, capture_output=True, text=True)
                    fragment = json.dumps(action)[1:-1] + '","duration":1}]}'
                    actions.append(action)
                    fragments.append(model.base_tokenizer.encode(fragment, add_special_tokens=False).ids)
                    outcomes.append(dict(exit_code=executed.returncode, stdout=executed.stdout, stderr=executed.stderr))
                assert outcomes[0]['exit_code'] == 0 and outcomes[1]['exit_code'] != 0
                assert fragments[0][:128] == fragments[1][:128]
                first_difference = next(i for i, (a, b) in enumerate(zip(*fragments)) if a != b)
                checks.append(dict(error_class=name, feedback=before.stderr, actions=actions,
                    fragments=fragments, prefix_ids_equal=True, first_difference_token=first_difference,
                    full_lengths=[len(x) for x in fragments], executed_outcomes=outcomes))
            output.write_text(json.dumps(dict(phase='prepared', pid=os.getpid(), checks=checks,
                identical_prefix_cannot_identify_later_repair=True, task_grades_used=False), indent=2)+'\n')
            if args.prepare_only:
                print(json.dumps(dict(prepared=len(checks), identical_prefixes=True)))
                return
            while claim is None:
                claim = acquire(args.api, 1, output.stem, 'native-repair-observability-probe')
                if claim is None:
                    await asyncio.sleep(5)
            for check in checks:
                model.repair_feedback = check['feedback']
                cases = memory.retrieve('Repair the observed program error.', check['feedback'])
                values = []
                for width in (128, None):
                    values.append([await model._candidate_potential(cases, ids[:width], usage)
                        for ids in check['fragments']])
                check.update(prefix_scores=values[0], full_command_scores=values[1],
                    full_command_distinguishes=values[1][0] > values[1][1],
                    cases=[x['task_name'] for x in cases])
            accounting = dict(zero_output=sum(x['completion_tokens'] for x in metas) == 0,
                inputs_accounted=sum(x['prompt_tokens'] for x in metas) == usage.prompt_tokens,
                requests_accounted=len(metas) == usage.base_score_requests == 12)
            result = dict(phase='terminal', pid=os.getpid(), endpoint=args.api, checks=checks,
                accounting=accounting, score_requests=len(metas), input_tokens=usage.prompt_tokens,
                identical_prefix_cannot_identify_later_repair=True,
                all_full_commands_distinguished=all(x['full_command_distinguishes'] for x in checks),
                scope='Independent public error repair observability; no benchmark performance claim.',
                task_grades_used=False, physical_output=0, Fable_calls=0)
            assert all(accounting.values())
            output.write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps({k:v for k,v in result.items() if k != 'checks'}))
    finally:
        await model._client.aclose()
        if claim:
            release(claim['token'], 'repair_observability_probe_terminal')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--api', default='http://127.0.0.1:18600/v1')
    parser.add_argument('--output', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    asyncio.run(main(parser.parse_args()))
