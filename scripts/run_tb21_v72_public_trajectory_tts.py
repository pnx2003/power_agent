"""Four full trajectories per task; public selection, optional executed audits."""

import argparse
import asyncio
import json
from pathlib import Path
import random

from harbor.job import Job
from harbor.models.job.config import JobConfig

from power_agent.public_trajectory_selection import select_ready
from scripts.run_tb21_v71_action_pool_power import BASE, PILOT_TASKS, build_config as build_v71


def pilot_tasks():
    all_tasks=json.loads(BASE.read_text())['datasets'][0]['task_names']
    extra=random.Random(20261072).sample(sorted(set(all_tasks)-set(PILOT_TASKS)), 8)
    return list(PILOT_TASKS)+extra


def build_config(arm='bon4', tasks=None, concurrency=8,
                 api_base='http://109.22.128.145:18600/v1', job_name=None):
    if arm not in ('bon4', 'verified-bon4'):
        raise ValueError('Unknown complete-trajectory arm')
    raw=build_v71('power', tasks or pilot_tasks(), concurrency, api_base,
                  job_name or f'tb21-v72-{arm}-pilot16-20261004').model_dump(mode='json')
    # Four different generator seeds and four isolated trial environments.
    # This is new BoN sampling, not rerunning an unchanged pass@1 baseline.
    raw['agents']=[]
    for candidate_id in range(4):
        raw['agents'].append(dict(
            name=f'v72-{arm}-candidate{candidate_id}',
            import_path='power_agent.public_trajectory_tts:PublicTrajectoryTTS',
            model_name='openai/Qwen/Qwen3.6-35B-A3B', n_concurrent=concurrency,
            concurrency_group=f'v72-{arm}', override_timeout_sec=14400,
            kwargs=dict(api_base=api_base, temperature=1., record_terminal_session=False,
                        model_info=dict(max_tokens=262144, max_input_tokens=180000,
                                        max_output_tokens=80000, input_cost_per_token=0.,
                                        output_cost_per_token=0., litellm_provider='openai', mode='chat'),
                        candidate_id=str(candidate_id), executable_audit=arm=='verified-bon4',
                        sampling_budget_sec=13800, sampling_boundary_reserve_sec=120,
                        max_public_audits=6, audit_max_tokens=16384,
                        audit_token_budget=98304, audit_timeout_sec=300,
                        llm_kwargs=dict(max_tokens=80000, timeout=600),
                        llm_call_kwargs=dict(seed=2026107200+candidate_id*104729)),
        ))
    return JobConfig.model_validate(raw)


def candidate_manifest(job):
    groups={}
    for config in job._trial_configs:
        task=config.task.path.name
        groups.setdefault(task, []).append(dict(
            candidate_id=config.agent.kwargs['candidate_id'], trial_name=config.trial_name,
            public_export=str(job.job_dir/config.trial_name/'agent/public_candidate.json')))
    return groups


async def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['bon4', 'verified-bon4'], default='bon4')
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--api-base', default='http://109.22.128.145:18600/v1')
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--job-name')
    parser.add_argument('--config-plan')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--select-only', type=Path)
    args=parser.parse_args()
    if args.select_only:
        manifest=json.loads((args.select_only/'public_candidate_manifest.json').read_text())
        await select_ready(manifest, args.api_base, 'Qwen/Qwen3.6-35B-A3B',
                           args.select_only/'public_selection')
        return
    config=(JobConfig.model_validate_json(Path(args.config_plan).read_text()) if args.config_plan
            else build_config(args.arm, args.tasks, args.concurrency, args.api_base, args.job_name))
    print(json.dumps(config.model_dump(mode='json'), indent=2), flush=True)
    if not args.run:
        return
    job=await Job.create(config)
    manifest=candidate_manifest(job)
    (job.job_dir/'public_candidate_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    api_base=config.agents[0].kwargs['api_base']
    await job.run()
    # Only public pre-verifier exports enter the selector. Harbor's reward
    # statistics are oracle coverage and MUST NOT be reported as selected accuracy.
    decisions=await select_ready(manifest, api_base, config.agents[0].model_name,
                                 job.job_dir/'public_selection', allow_missing=True)
    # Evaluate only after every available public choice has been frozen.
    from scripts.analyze_v72_public_trajectory_tts import summarize
    baseline={row['task']:row for row in json.loads(
        Path('artifacts/full2_clean_latest_20261004.json').read_text())['tasks']}
    summary=summarize(job.job_dir, baseline)
    (job.job_dir/'public_selection_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(public_choices_frozen=len(decisions), tasks=len(manifest)), indent=2), flush=True)


if __name__=='__main__':
    asyncio.run(main())
