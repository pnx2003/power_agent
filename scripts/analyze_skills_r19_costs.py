"""Read original Skills attempts and existing history; do not run actors or graders."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from scripts.run_v83_skillsbench import ROOT, MANIFEST
from scripts.run_tb21_v79_sampling import alive
from scripts.refill_skills_archive_preagent import eligible
from scripts.watch_skills_mapped_official_scores import observe
from scripts.analyze_v68_results import result_metadata

OUTPUT = ROOT / 'artifacts/skills_r19_official_cost_diagnosis_20261011.json'
HISTORY = Path('/cpfs01/pnx/skillsbench-runs/qwen36_msa_agentbay_v1_20260920_01/standard-87-v8-remote109-build2-ustc-official-timeout-w8')


def seconds(times):
    if not times or not times.get('started_at') or not times.get('finished_at'):
        return None
    return (datetime.fromisoformat(times['finished_at'].replace('Z', '+00:00')) - datetime.fromisoformat(times['started_at'].replace('Z', '+00:00'))).total_seconds()


def event_costs(path):
    source = path.parent / 'agent/cumulative_mcmc_events.jsonl'
    events = [json.loads(line) for line in source.read_text().splitlines()] if source.exists() else []
    summaries = [e for e in events if e.get('event') == 'practical_experience_mh_summary']
    summary = summaries[-1] if summaries else {}
    proposals = [e for e in events if e.get('event') in ('exact_token_proposal', 'exact_token_proposal_failed')]
    stages = [e for e in events if e.get('event') == 'exact_token_stage_selected']
    stage_rows = [dict(stage=e.get('stage'), wall_seconds=e.get('stage_wall_seconds')) for e in stages]
    return dict(event_source=str(source), summary_present=bool(summaries),
                scored_proposals=summary.get('scored_proposals'), accepted_proposals=summary.get('accepted_proposals'), proposal_timeouts=summary.get('proposal_timeouts'),
                reported_sampling_compute=summary.get('sampling_compute'),
                recorded_proposal_windows=len(proposals),
                recorded_proposal_wall_seconds=sum(e.get('proposal_wall_seconds', 0) for e in proposals),
                completed_recorded_stages=stage_rows,
                completed_recorded_stage_wall_seconds=sum(e.get('stage_wall_seconds', 0) for e in stages),
                interrupted_stages=[dict(stage=e.get('stage'), reason=e.get('reason')) for e in events if e.get('event') == 'sampling_interrupted'])


def historical(row, cell):
    path = HISTORY / row['task'] / 'result.json'
    if not path.exists():
        return dict(result=None, available=False)
    result = json.loads(path.read_text())
    tail = result.get('verifier_output_tail') or ''
    cfg = json.loads(Path(cell['config']).read_text())
    model = cfg['agents'][0]['model_name'].removeprefix('openai/')
    complete = bool(re.search(r'=+ .*\b(?:passed|failed|errors?)\b.* in [\d.]+s', tail)) or bool(re.search(r'Total tests:\s*\d+', tail))
    runtime_bug = 'UnboundLocalError:' in tail or 'ImportError:' in tail or 'ModuleNotFoundError:' in tail
    match = result.get('model') == model and result.get('max_output_tokens') == cfg['agents'][0]['kwargs']['llm_kwargs']['max_tokens'] and result.get('agent_timeout_sec') == cell['agent_timeout_sec']
    missing = ['n_input_tokens', 'n_output_tokens', 'n_cache_tokens', 'actor_wall_seconds']
    return dict(result=str(path), available=True, score=result.get('score'), harness=result.get('harness'),
                same_model_response_cap_and_official_agent_timeout=match,
                reported_official_tests_reached_summary=complete,
                official_runtime_bug=runtime_bug, agent_error=result.get('agent_error'),
                descriptive_grade_usable=result.get('score') is not None and complete and not runtime_bug,
                exact_actor_configuration_match=False,
                reference_total_elapsed_seconds=result.get('elapsed_seconds'),
                missing_cost_fields=[k for k in missing if k not in result],
                use='Existing descriptive reference only: MSA cowork harness differs from frozen Harbor PracticalExperienceMH actor, prompt/guide, environment and model-service state. Total elapsed also includes preparation and grading.')


def aggregate(rows):
    accepted = sum(r['mh'].get('accepted_proposals') or 0 for r in rows)
    scored = sum(r['mh'].get('scored_proposals') or 0 for r in rows)
    return dict(tasks=len(rows), passes=sum(r['reward'].get('reward') == 1 for r in rows),
                scored_proposals=scored, accepted_proposals=accepted, accepted_over_scored=accepted / scored if scored else None,
                proposal_timeouts=sum(r['mh'].get('proposal_timeouts') or 0 for r in rows),
                actor_wall_seconds=sum(r['actor_wall_seconds'] or 0 for r in rows),
                recorded_proposal_wall_seconds=sum(r['mh']['recorded_proposal_wall_seconds'] for r in rows),
                completed_recorded_stage_wall_seconds=sum(r['mh']['completed_recorded_stage_wall_seconds'] for r in rows),
                reported_generation_RPC_seconds=sum((r['mh']['reported_sampling_compute'] or {}).get('proposal_generation_time_sec', 0) for r in rows),
                base_score_requests=sum((r['mh']['reported_sampling_compute'] or {}).get('base_score_requests', 0) for r in rows),
                actor_tokens={k: sum(r['actor_usage'].get(k) or 0 for r in rows) for k in ('n_input_tokens', 'n_output_tokens', 'n_cache_tokens')},
                cost_usd_available_tasks=sum(r['actor_usage'].get('cost_usd') is not None for r in rows))


def main():
    manifest = json.loads(MANIFEST.read_text())
    observation = observe()
    cells = {c['task']: c for c in manifest['cells']}
    rows = []
    diagnoses = {
        'bike-rebalance': 'Optimization miss: 19/20 official tests passed, submitted cost10.210144 exceeds allowed8.758390.',
        'exam-block-sequencing': 'Feasible schedule, but objective reported4087 instead of4167; recomputed4167 exceeds oracle allowance4084.98. Official1/3 passed.',
        'energy-market-pricing': 'Official4 fixture assertions fail because actor /root/report.json absent. Integration and original test execution succeeded.',
        'energy-unit-commitment': 'Official14 fixture assertions fail because actor /root/report.json absent after sampling deadline; repeated sparse-matrix code repair, no final report.',
        'dynamic-object-aware-egomotion': 'Motion macroF1 .221033868 below .5 and19 masks instead of18.',
        'citation-check': 'Two fake citations detected instead of three; missed Blockchain Applications in Supply Chain Management.',
        'financial-modeling-qa': 'Official3/4 passed; numeric answer24 instead of23.',
        'civ6-adjacency-optimizer': 'Official9/10 passed; adjacency5 instead of required9.',
        'earthquake-phase-association': 'Original official helper raises UnboundLocalError for an empty predicted event window (0 predicted versus102 truth). Keep raw0 separately; no complete error-free verifier grade and no test edits.'}
    for row in observation['completed_mapped_scores']:
        path = Path(row['result'])
        stdout_path = Path(row['stdout_path'])
        stdout = stdout_path.read_text(errors='replace') if stdout_path.exists() else ''
        row['official_stdout_artifact_present'] = stdout_path.exists()
        if not stdout and row.get('test_summary_evidence') == 'ctrf.json':
            ctrf = json.loads((path.parent/'verifier/ctrf.json').read_text())
            stdout = '\n'.join(t.get('trace', '') for t in ctrf['results'].get('tests', []))
        runtime = bool(re.search(r'UnboundLocalError:|ImportError:|ModuleNotFoundError:', stdout))
        custom = row.get('custom_official_evidence') or {}
        row['grade_classification'] = ('missing_official_test_integration_invalid' if row['missing_official_test_path'] else 'official_runtime_exception' if runtime else 'official_tests_completed' if row['official_tests_executed'] else custom.get('classification', 'unresolved_no_official_test_summary'))
        row['actor_wall_seconds'] = seconds(row['agent_execution'])
        row['official_agent_timeout_seconds'] = cells[row['task']]['agent_timeout_sec']
        row['actor_wall_deadline_difference_seconds'] = row['official_agent_timeout_seconds'] - row['actor_wall_seconds'] if row['actor_wall_seconds'] is not None else None
        row['mh'] = event_costs(path)
        row['failure_diagnosis'] = diagnoses.get(row['task'])
        row['evidence_lines'] = list(dict.fromkeys(line.strip() for line in stdout.splitlines() if line.startswith('E ') and not 'http' in line))[:12]
        row['existing_base_reference'] = historical(row, cells[row['task']])
        rows.append(row)
    valid = [r for r in rows if r['grade_classification'] == 'official_tests_completed']
    exceptions = [r for r in rows if r['grade_classification'] != 'official_tests_completed']
    descriptive_pairs = [r for r in valid if r['existing_base_reference'].get('descriptive_grade_usable') and r['existing_base_reference'].get('same_model_response_cap_and_official_agent_timeout')]
    pair_summary = dict(tasks=len(descriptive_pairs),
                        task_names=[r['task'] for r in descriptive_pairs],
                        method_passes=sum(r['reward'].get('reward') == 1 for r in descriptive_pairs),
                        historical_passes=sum(r['existing_base_reference']['score'] == 1 for r in descriptive_pairs),
                        method_only_passes=sum(r['reward'].get('reward') == 1 and r['existing_base_reference']['score'] != 1 for r in descriptive_pairs),
                        historical_only_passes=sum(r['reward'].get('reward') != 1 and r['existing_base_reference']['score'] == 1 for r in descriptive_pairs),
                        causal_MH_gain_estimate=False,
                        limitation='Different harness/guide/environment and no fair cost accounting; small currently completed cohort. Invalid historical verifier zeros are excluded rather than counted as model failures.')
    preagent = []
    for cell in manifest['cells']:
        for path in Path(cell['job']).glob('*/result.json'):
            result = result_metadata(path)
            if result.get('exception') and result.get('agent_execution') is None:
                preagent.append(dict(task=cell['task'], result=str(path), status=cell['status'], actor_process_live=alive(cell.get('pid')),
                                     exception_type=result['exception'].get('exception_type'),
                                     archive_preagent_refill=cell.get('archive_preagent_refill'),
                                     eligible_for_first_transport_refill=eligible(cell) is not None))
    native = json.loads((ROOT/'artifacts/skills_verifier_path_native_20261011.json').read_text())
    native_result = json.loads(Path(native['original_result']).read_text())
    enterprise = cells['enterprise-information-search']
    enterprise_logs = list(Path(enterprise['job']).glob('*/trial.log'))
    enterprise_text = enterprise_logs[0].read_text(errors='replace') if enterprise_logs else ''
    enterprise_agent_files = list(Path(enterprise['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
    refills = json.loads((ROOT/'artifacts/skills_verifier_integration_refill_queue_20261011.json').read_text())
    out = dict(at=datetime.now(timezone.utc).isoformat(), read_only_diagnostic=True, no_model_calls=True,
               original_tasks=87, raw_results_or_actor_configuration_changed=False,
               scheduler=dict(pid=manifest['scheduler_pid'], live=alive(manifest['scheduler_pid'], b'scripts.run_v83_skillsbench')),
               current_status_counts=dict(Counter(c['status'] for c in manifest['cells'])),
               live_mapped_tasks=observation['live_mapped_tasks'],
               error_free_official_execution=aggregate(valid),
               passed_task_costs=aggregate([r for r in valid if r['reward'].get('reward') == 1]),
               failed_task_costs=aggregate([r for r in valid if r['reward'].get('reward') != 1]),
               separate_official_runtime_or_integration_invalid=exceptions,
               rows=rows,
               separate_original_saved_output_native=dict(task=native['task'], original_raw_reward=native_result['verifier_result']['rewards'], corrected_reward=1, original_actor_costs=native_result['agent_result'], original_actor_rerun=False, official_test_summary=native['test_summary'], native_evidence=str(ROOT/'artifacts/skills_verifier_path_native_20261011.json')),
               current_preagent_errors=preagent,
               historical_descriptive_pairs=pair_summary,
               enterprise_maintenance=dict(task=enterprise['task'], status=enterprise['status'], pid=enterprise.get('pid'), host=enterprise['host'], verifier_integration_refill=enterprise.get('verifier_integration_refill'), original_attempts_preserved=enterprise.get('previous_verifier_integration_attempts'), cumulative_unique_verifier_integration_refills=len(refills['refills']),
                                           runner_live=alive(enterprise.get('pid')), actual_actor_events_present=bool(enterprise_agent_files),
                                           trial_log=str(enterprise_logs[0]) if enterprise_logs else None,
                                           preparation_evidence=[line for line in enterprise_text.splitlines() if line.startswith('[skills-archive] native image ready') or line.startswith('[skills-archive] transferred image')],
                                           reason='Old official-test-path failure, original VM deleted, complete output not saved; one authorized original-task refill, no new base. Running runner may still be preparing environment; it does not imply actor started.'),
               cost_interpretation=dict(
                   actual_MH_wall='Sum only exact_token_proposal/exact_token_proposal_failed proposal_wall_seconds; includes branch restoration, fork, model/tools and decision/failure. Excludes unavailable unfinished windows. Do not also sum cumulative mcmc_deferred fields.',
                   recorded_complete_stage_wall='Sum emitted exact_token_stage_selected stage_wall_seconds; contains incumbent plus proposal/tools. Interrupted last stage may be absent, so this is not total actor elapsed.',
                   generation_RPC='sampling_compute.proposal_generation_time_sec is named proposal but every suffix generation including incumbent is tagged proposal_generation; it is total reported generation RPC time, not MH incremental overhead. Nested with stage/proposal times; do not add them.',
                   source_evidence=['power_agent/experience_sampling_ablation.py:10', 'power_agent/incremental_mcmc_power_smc.py:305', '/cpfs01/pnx/terminal-bench-2-1/research/sampling/power_sampling.py:46'],
                   actor_tokens='Reported input/output/cache includes both incumbent and MH. Cache tokens are not billed dollars; input minus cache is diagnostic only.',
                   exact_existing_base_found=False, same_configuration_cost_multiplier=None,
                   reason='Available existing Skills history uses a different MSA cowork harness and has no token/cache/actor-only timing accounting. A fair MH/no-MH cost ratio cannot be inferred from it.',
                   historical_selection='Use latest existing v8 USTC historical run for all tasks uniformly, not chosen by reward; no fallback cherry-picking or new baseline calls.', historical_root=str(HISTORY)))
    # Keep native actor accounting concise and credential-free.
    out['separate_original_saved_output_native']['original_actor_costs'] = {k: native_result['agent_result'].get(k) for k in ('n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd')}
    OUTPUT.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(dict(output=str(OUTPUT), official=out['error_free_official_execution'], classifications=dict(Counter(r['grade_classification'] for r in rows)), scheduler=out['scheduler'], existing_base_exact_match=False, enterprise_refill_status=enterprise['status'])))


if __name__ == '__main__':
    main()
