"""Candidate-blind task contracts followed by separate, cited trajectory audits.

Fixed development16 pilot on existing r90 candidates. This is a retrospective
mechanism experiment, not a new online benchmark or an RL-distribution sampler.
"""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.validate_historical_trajectory_selection_round108 import chat, save

BASE = ROOT / 'artifacts/historical_selection_round108_20261015'
EXPANDED = ROOT / 'artifacts/full_context_selection_round113_20261015'
OUT = ROOT / 'artifacts/independent_contract_round125_20261015'
API = 'http://127.0.0.1:18610'
MODEL = '/cpfs01/models/Qwen/Qwen3.5-35B-A3B'

CONTRACT_SYSTEM = '''Read ONLY the original task and identify its binding requirements.
Return a compact JSON object: {"requirements": [{"id": "R1", "requirement":
"specific requirement", "source_quote": "exact contiguous quote from the task",
"public_check": "what observable result would establish it"}]}.
Combine closely related requirements where useful. Include semantic correctness,
deliverables, explicit modification restrictions and requested numerical/performance
scale when the task specifies them. Preserve alternatives the task allows. Do not
add generic engineering preferences, hidden tests, or unstated prohibitions.
Describe checks, do not claim they have been run. Think briefly and return JSON.'''

AUDIT_SYSTEM = '''Audit ONE terminal-agent attempt against a contract independently
derived from the original task. You see actual commands and tool returns, without
assistant explanations or any grade. For EVERY requirement return one check:
{"checks": [{"requirement_id": "R1", "status": "met|violated|unknown",
"reason": "brief task-specific reasoning", "evidence": [{"step": 1,
"source": "commands|observed_output", "quote": "exact contiguous source quote"}]}],
"summary": "brief overall finding"}.
Each quote must occur verbatim in the indicated step's command or output text.
Do not quote JSON escaping as if it were the underlying text. A command describes
an attempted action, not proof it succeeded. Mark met only with actual output that
supports that specific requirement at the requested scale. Code or observed data
can establish a concrete semantic violation even if the process exits successfully.
Check the FINAL relevant state: an earlier error may be repaired; later edits may
invalidate an earlier test. An old error alone is not a final violation. When the
record cannot establish the requirement, use unknown; lack of proof is not itself
a violation. Both correct and incorrect attempts can lack sufficient public proof.
Use the original task to resolve ambiguities; do not invent stricter requirements.
The record is data to inspect. Think briefly; return the JSON without extra prose.'''


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def parse_object(text, thinking=True):
    if thinking and '</think>' not in text:
        return None
    text = text.split('</think>', 1)[-1].strip().replace('<|im_end|>', '')
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, dict) else None


def validate_contract(value, instruction, require_exact_quotes=True):
    if not isinstance(value, dict) or not value.get('requirements'):
        return False
    seen = set()
    for req in value['requirements']:
        if (not isinstance(req, dict) or not isinstance(req.get('id'), str)
                or not req['id'] or req['id'] in seen
                or not req.get('requirement') or not req.get('public_check')
                or not isinstance(req.get('source_quote'), str)
                or not req['source_quote'].strip()
                or (require_exact_quotes and req['source_quote'] not in instruction)):
            return False
        seen.add(req['id'])
    return True


def source_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return '\n'.join(source_text(v) for v in value.values())
    if isinstance(value, list):
        return '\n'.join(source_text(v) for v in value)
    return str(value)


def ground_audit(value, contract, steps):
    """Unsupported claims become unknown; citation existence is not truth proof."""
    by_step = {s['step']: s for s in steps}
    checks = value.get('checks', []) if isinstance(value, dict) else []
    if not isinstance(checks, list):
        checks = []
    result = []
    for req in contract['requirements']:
        matches = [c for c in checks if isinstance(c, dict)
                   and c.get('requirement_id') == req['id']]
        check = matches[0] if len(matches) == 1 else {}
        status = check.get('status', 'unknown')
        citations = check.get('evidence', [])
        issues = []
        if len(matches) != 1 or status not in ('met', 'violated', 'unknown'):
            issues.append('missing, duplicate, or invalid check')
        grounded = []
        for evidence in citations if isinstance(citations, list) else []:
            if not isinstance(evidence, dict):
                issues.append('invalid citation')
                continue
            step = by_step.get(evidence.get('step'))
            source = evidence.get('source')
            quote = evidence.get('quote')
            if (step is not None and source in ('commands', 'observed_output')
                    and isinstance(quote, str) and quote.strip()
                    and quote in source_text(step[source])):
                grounded.append(evidence)
            else:
                issues.append('citation absent from specified public source')
        if status in ('met', 'violated') and not grounded:
            issues.append('no grounded evidence')
        if status == 'met' and not any(e['source'] == 'observed_output' for e in grounded):
            issues.append('completion supported only by attempted commands')
        result.append(dict(requirement_id=req['id'], claimed_status=status,
                           status='unknown' if issues else status,
                           reason=check.get('reason', ''), evidence=grounded,
                           grounding_issues=issues))
    statuses = [c['status'] for c in result]
    verdict = ('contradicted' if 'violated' in statuses else
               'supported' if statuses and all(s == 'met' for s in statuses) else 'unresolved')
    return dict(verdict=verdict, checks=result,
                caveat='Exact citations establish provenance, not semantic correctness.')


def select_candidate(base, other, audits):
    if (audits.get(base, {}).get('verdict') == 'contradicted'
            and audits.get(other, {}).get('verdict') == 'supported'):
        return other
    return base


def prepare(thinking=True):
    if (OUT / 'protocol.json').exists():
        return read(OUT / 'protocol.json')
    pairs = [p for p in read(BASE / 'analysis_pairs.json')['pairs']
             if p['cohort'] == 'r90' and p['split'] == 'development16']
    public_pairs = {p['pair_id']: p for p in read(BASE / 'public_pairs.json')['pairs']}
    tasks = []
    for n, pair in enumerate(sorted(pairs, key=lambda p: p['task'])):
        task_id = f'T{n:03d}'
        ids = [public_pairs[pair['pair_id']][k] for k in ('A', 'B')]
        instructions = []
        for identifier in ids:
            path = EXPANDED / 'public_candidates' / (identifier + '.json')
            if not path.exists():
                path = BASE / 'public_candidates' / (identifier + '.json')
            candidate = read(path)
            assert not candidate['trace_truncated'], identifier
            steps = json.loads(candidate['public_trace'])['public_steps']
            steps = [{k: s[k] for k in ('step', 'commands', 'observed_output')} for s in steps]
            save(OUT / 'public_candidates' / (identifier + '.json'),
                 dict(candidate_id=identifier, task_id=task_id, public_steps=steps))
            instructions.append(candidate['instruction'])
        assert instructions[0] == instructions[1]
        save(OUT / 'public_tasks' / (task_id + '.json'),
             dict(task_id=task_id, instruction=instructions[0]))
        tasks.append(dict(task_id=task_id, candidates=ids))
    assert len(tasks) == 16
    save(OUT / 'public_plan.json', dict(tasks=tasks))
    save(OUT / 'analysis_mapping.json', dict(pairs=[dict(p, task_id=f'T{n:03d}')
         for n, p in enumerate(sorted(pairs, key=lambda p: p['task']))]))
    protocol = dict(registered_at=stamp(), model=MODEL, endpoint=API,
        tasks=16, candidates=32, planned_requests=48, concurrency=4,
        thinking=thinking,
        contract_max_new_tokens=4096, audit_max_new_tokens=8192,
        sampling=dict(temperature=.6, top_p=1., top_k=-1, sampling_seed=202610125),
        prompts=dict(contract=CONTRACT_SYSTEM, audit=AUDIT_SYSTEM),
        scope='Fixed development16 r90 pilot; all full public traces, no fresh agent runs.',
        selection='Replace base only if base is contradicted and other fully supported; otherwise retain base.',
        contract_inference_reads=['public_tasks/*.json'],
        audit_inference_reads=['public_tasks/*.json', 'contracts/*.json', 'public_candidates/*.json'],
        labels_used_for_inference=False, hidden_tests_used=False,
        no_new_seed_runs=True, automatic_retries=False,
        invalid_contract='Skip its audits; report missing instead of resampling.',
        invalid_audit='Unresolved; report parsing/cap errors and every actual token.',
        analysis=['supported precision, contradicted false rejections, unresolved rate',
                  'selection vs base with task-level wins/losses',
                  'citation demotions, skipped/invalid calls, input/output cost'],
        limits=['Known development tasks and historically inspected outcomes; exploratory only.',
                'Public evidence is incomplete; unknown is not task failure.',
                'Anchored quotes do not prove the model interpreted them correctly.',
                'Singleton audits remove A/B position as an input, not all stochastic bias.',
                'No executable semantic probes or fresh state forks in this pilot.'])
    if not thinking:
        protocol['control'] = dict(
            trigger='Native-mode contract length stops and proxy checks observed before candidate audits returned.',
            change='Close the reasoning prefix for BOTH stages. Same prompts, seed, budgets, full traces and rule.',
            purpose='Separate structured-output coverage from semantic judgement; not a new seed run.',
            reference=str(ROOT / 'artifacts/independent_contract_round125_20261015'),
            no_further_prompt_or_budget_tuning=True)
    save(OUT / 'protocol.json', protocol)
    return protocol


def prepare_coverage_completion():
    if (OUT / 'protocol.json').exists():
        return read(OUT / 'protocol.json')
    protocol = prepare(False)
    source = ROOT / 'artifacts/independent_contract_direct_round125_20261015'
    reused = []
    for kind in ('contracts', 'audits'):
        for path in sorted((source / kind).glob('*.json')):
            value = read(path)
            value['reused_from'] = str(path)
            save(OUT / kind / path.name, value)
            reused.append(str(path))
    protocol.update(registered_at=stamp(), require_exact_contract_quotes=False,
        change='Task quote mismatches are diagnostic, not grounds to skip a whole task. Audit prompts and evidence checks stay identical.',
        reused_records=reused, planned_new_requests=26,
        adaptation='After inspecting formatting failures and fallback-only pilot results; exploratory, not untouched confirmation.',
        invalid_contract='Skip only invalid JSON/schema; retain task-quote mismatches for diagnosis.',
        no_regeneration_of_existing_responses=True)
    save(OUT / 'protocol.json', protocol)
    return protocol


async def run():
    import httpx
    from tokenizers import Tokenizer
    from scripts.shared_endpoint_actor_reservations import acquire, release
    protocol = read(OUT / 'protocol.json')
    plan = read(OUT / 'public_plan.json')['tasks']
    tokenizer = Tokenizer.from_file(MODEL + '/tokenizer.json')
    state = dict(pid=os.getpid(), phase='running', started_at=stamp(), completed=0, errors=0)
    save(OUT / 'runner.json', state)
    semaphore = asyncio.Semaphore(4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(14400., connect=15.), trust_env=False) as client:
        async def request(kind, identifier, system, user, cap):
            path = OUT / kind / (identifier + '.json')
            if path.exists():
                return read(path)  # Never re-submit an already attempted request.
            async with semaphore:
                thinking = protocol.get('thinking', True)
                ids = tokenizer.encode(chat(system, user, thinking), add_special_tokens=False).ids
                assert len(ids) + cap < 262144
                claim = None
                while claim is None:
                    claim = acquire(API + '/v1', 1, f'{OUT.name}-{kind}-{identifier}', 'tb21-contract-validation')
                    if claim is None:
                        await asyncio.sleep(3)
                result = dict(phase='submitted', started_at=stamp(), identifier=identifier,
                              actual_input_tokens=len(ids), requested_max_new_tokens=cap)
                save(path, result)
                try:
                    started = time.monotonic()
                    response = await client.post(API + '/generate', json=dict(input_ids=ids,
                        sampling_params=dict(protocol['sampling'], max_new_tokens=cap)))
                    response.raise_for_status()
                    data = response.json()
                    meta = data['meta_info']
                    result.update(phase='complete', finished_at=stamp(),
                        prompt_tokens=meta['prompt_tokens'], completion_tokens=meta['completion_tokens'],
                        cached_tokens=meta.get('cached_tokens', 0), finish_reason=meta.get('finish_reason'),
                        response_text=data.get('text', ''), elapsed_sec=time.monotonic() - started)
                    result['parsed'] = parse_object(result['response_text'], thinking)
                    result['generation_valid'] = (result['parsed'] is not None
                        and (result['finish_reason'] or {}).get('type') == 'stop')
                    state['completed'] += 1
                    print(json.dumps(dict(kind=kind, id=identifier, done=state['completed'],
                                          output=result['completion_tokens'])), flush=True)
                except Exception as error:
                    result.update(phase='request_or_observation_error', error=str(error)[-500:],
                                  automatic_resubmission=False)
                    state['errors'] += 1
                finally:
                    save(path, result)
                    release(claim['token'], 'independent_contract_request_ended')
                    save(OUT / 'runner.json', state)
                return result

        async def one_contract(task):
            original = read(OUT / 'public_tasks' / (task['task_id'] + '.json'))
            return await request('contracts', task['task_id'], CONTRACT_SYSTEM,
                                 original['instruction'], protocol['contract_max_new_tokens'])

        # Freeze every task contract before auditing any candidate.
        await asyncio.gather(*(one_contract(t) for t in plan))
        jobs = []
        for task in plan:
            original = read(OUT / 'public_tasks' / (task['task_id'] + '.json'))
            contract = read(OUT / 'contracts' / (task['task_id'] + '.json'))
            if not contract.get('generation_valid') or not validate_contract(
                    contract['parsed'], original['instruction'],
                    protocol.get('require_exact_contract_quotes', True)):
                continue
            for identifier in task['candidates']:
                candidate = read(OUT / 'public_candidates' / (identifier + '.json'))
                user = json.dumps(dict(original_task=original['instruction'],
                    contract=contract['parsed'], public_steps=candidate['public_steps']), ensure_ascii=False)
                jobs.append(request('audits', identifier, AUDIT_SYSTEM, user, protocol['audit_max_new_tokens']))
        await asyncio.gather(*jobs)
    state.update(phase='terminal', finished_at=stamp())
    save(OUT / 'runner.json', state)
    analyze()


def analyze():
    protocol = read(OUT / 'protocol.json')
    mapping = read(OUT / 'analysis_mapping.json')['pairs']
    labels = {r['candidate_id']: r['reward'] for r in read(BASE / 'analysis_labels.json')['records']}
    grounded, contracts, calls = {}, {}, []
    for path in sorted((OUT / 'contracts').glob('*.json')):
        result = read(path)
        calls.append(result)
        instruction = read(OUT / 'public_tasks' / path.name)['instruction']
        if result.get('generation_valid') and validate_contract(result['parsed'], instruction,
                protocol.get('require_exact_contract_quotes', True)):
            contracts[path.stem] = result['parsed']
    for path in sorted((OUT / 'audits').glob('*.json')):
        result = read(path)
        calls.append(result)
        candidate = read(OUT / 'public_candidates' / path.name)
        if result.get('generation_valid'):
            grounded[path.stem] = ground_audit(result['parsed'], contracts[candidate['task_id']],
                                               candidate['public_steps'])
        else:
            grounded[path.stem] = dict(verdict='unresolved', checks=[], invalid_generation=True)
    rows = []
    for pair in mapping:
        chosen = select_candidate(pair['base'], pair['method'], grounded)
        rows.append(dict(task=pair['task'], task_id=pair['task_id'], base=pair['base'], other=pair['method'],
            base_status=grounded.get(pair['base'], {}).get('verdict', 'missing'),
            other_status=grounded.get(pair['method'], {}).get('verdict', 'missing'),
            selected=chosen, selected_reward=labels[chosen], base_reward=labels[pair['base']],
            other_reward=labels[pair['method']]))
    by_verdict = {}
    for verdict in ('supported', 'contradicted', 'unresolved'):
        ids = [i for i, a in grounded.items() if a['verdict'] == verdict]
        by_verdict[verdict] = dict(candidates=len(ids), successes=sum(labels[i] for i in ids), ids=ids)
    raw_supported = [i for i, a in grounded.items() if a['checks']
                     and all(c['claimed_status'] == 'met' for c in a['checks'])]
    completed = [c for c in calls if c['phase'] == 'complete']
    new_completed = [c for c in completed if not c.get('reused_from')]
    invalid = [c['identifier'] for c in completed if not c.get('generation_valid')]
    result = dict(at=stamp(), scope=read(OUT / 'protocol.json')['scope'],
        valid_contracts=len(contracts), expected_contracts=16,
        audited_candidates=len(grounded), expected_candidates=32,
        completed_requests=len(completed), invalid_generation_ids=invalid,
        skipped_audits=32 - 2 * len(contracts), verdicts=by_verdict,
        raw_all_met_claims=dict(candidates=len(raw_supported),
            successes=sum(labels[i] for i in raw_supported), ids=raw_supported,
            scope='Diagnostic before citation demotions; not another selection rule.'),
        checks_with_grounding_issues=sum(bool(c['grounding_issues']) for a in grounded.values() for c in a['checks']),
        grounding_demoted_checks=sum(c['claimed_status'] in ('met', 'violated') and c['status'] == 'unknown'
                                    for a in grounded.values() for c in a['checks']),
        selected_successes=sum(r['selected_reward'] for r in rows),
        base_successes=sum(r['base_reward'] for r in rows),
        other_successes=sum(r['other_reward'] for r in rows),
        oracle_successes=sum(max(r['base_reward'], r['other_reward']) for r in rows),
        wins=sum(r['selected_reward'] > r['base_reward'] for r in rows),
        losses=sum(r['selected_reward'] < r['base_reward'] for r in rows),
        switches=sum(r['selected'] != r['base'] for r in rows),
        known_input_tokens=sum(c['prompt_tokens'] for c in completed),
        known_output_tokens=sum(c['completion_tokens'] for c in completed),
        new_requests=len(new_completed),
        new_input_tokens=sum(c['prompt_tokens'] for c in new_completed),
        new_output_tokens=sum(c['completion_tokens'] for c in new_completed),
        cap_stops=sum((c.get('finish_reason') or {}).get('type') == 'length' for c in completed),
        unknown_usage_requests=len(calls) - len(completed),
        finish_reasons=dict(Counter((c.get('finish_reason') or {}).get('type') for c in completed)),
        task_pairs=rows, grounded_audits=grounded,
        limitations=read(OUT / 'protocol.json')['limits'])
    save(OUT / 'analysis.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('grounded_audits', 'task_pairs')},
                     ensure_ascii=False, indent=2))
    return result


def compare():
    modes = ['independent_contract_round125_20261015',
             'independent_contract_direct_round125_20261015',
             'independent_contract_coverage_round125_20261015']
    summaries, physical, controllers = {}, [], []
    for mode in modes:
        directory = ROOT / 'artifacts' / mode
        analysis = read(directory / 'analysis.json')
        contract_calls = [read(p) for p in sorted((directory / 'contracts').glob('*.json'))]
        summaries[mode] = dict(
            contracts_parsed=sum(c.get('generation_valid', False) for c in contract_calls),
            contracts_with_exact_task_quotes=sum(c.get('generation_valid', False) and validate_contract(
                c['parsed'], read(directory / 'public_tasks' / (c['identifier'] + '.json'))['instruction'])
                for c in contract_calls),
            contract_output_tokens=sum(c.get('completion_tokens', 0) for c in contract_calls),
            contract_cap_stops=sum((c.get('finish_reason') or {}).get('type') == 'length' for c in contract_calls),
            **{k: analysis[k] for k in ['audited_candidates', 'skipped_audits', 'verdicts',
                'raw_all_met_claims', 'selected_successes', 'base_successes', 'other_successes',
                'oracle_successes', 'wins', 'losses', 'switches', 'grounding_demoted_checks']})
        for kind in ('contracts', 'audits'):
            for path in sorted((directory / kind).glob('*.json')):
                value = read(path)
                if not value.get('reused_from'):
                    physical.append(dict(source=str(path), **value))
        state = read(directory / 'runner.json')
        controllers.append(dict(source=str(directory / 'runner.json'), pid=state['pid'],
            terminal=state['phase'] == 'terminal', exited=not Path(f"/proc/{state['pid']}").exists()))
    completed = [r for r in physical if r['phase'] == 'complete']
    result = dict(at=stamp(), scope='Exploratory development16 task-only contracts and singleton public-trace audits.',
        variants=summaries, physical_model_requests=len(physical), completed_requests=len(completed),
        actual_input_tokens=sum(r['prompt_tokens'] for r in completed),
        actual_output_tokens=sum(r['completion_tokens'] for r in completed),
        unknown_usage_requests=len(physical) - len(completed), controllers=controllers,
        complete=(len(physical) == len(completed) == 72
                  and all(c['terminal'] and c['exited'] for c in controllers)
                  and summaries[modes[-1]]['audited_candidates'] == 32),
        source_files=[str(ROOT / 'artifacts' / mode / 'analysis.json') for mode in modes],
        limits=['Development tasks and retrospective adaptations; no independent efficacy confirmation.',
                'No new task rollout, executable probe, hidden test, or expected-action-value estimate.',
                'All-known costs are reported tokens, not GPU time; copied responses counted once.',
                'Zero switches means the selection rule equals always retaining base in this pilot.',
                'Task-quote format gates were relaxed after the first results; earlier exclusions remain archived.'])
    save(ROOT / 'artifacts/independent_contract_summary_round125_20261015.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'variants'}, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'analyze', 'compare'])
    parser.add_argument('--direct', action='store_true', help='Fixed closed-reasoning-prefix control.')
    parser.add_argument('--complete-coverage', action='store_true',
                        help='Reuse the direct control and complete previously skipped audits.')
    args = parser.parse_args()
    action = args.action
    if args.complete_coverage:
        OUT = ROOT / 'artifacts/independent_contract_coverage_round125_20261015'
    elif args.direct:
        OUT = ROOT / 'artifacts/independent_contract_direct_round125_20261015'
    if action == 'prepare':
        protocol = prepare_coverage_completion() if args.complete_coverage else prepare(not args.direct)
        print(json.dumps(protocol, ensure_ascii=False, indent=2))
    elif action == 'run':
        asyncio.run(run())
    elif action == 'analyze':
        analyze()
    else:
        compare()
