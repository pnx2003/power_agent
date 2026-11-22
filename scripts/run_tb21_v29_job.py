"""Run the factorial job with metrics for explicitly listed task sources.

The installed Harbor resolves metrics for datasets and 'adhoc', but omits
named sources on explicit TaskConfigs. Its first progress update then indexes
an empty metric list. Keep the correction local to this experiment runner.
"""

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.metrics.mean import Mean
from harbor.models.job.config import JobConfig


ROOT = Path(__file__).resolve().parents[1]


class ExplicitSourceJob(Job):
    @staticmethod
    async def _resolve_metrics(config, task_configs):
        metrics = await Job._resolve_metrics(config, task_configs)
        for task in task_configs:
            source = task.source or 'adhoc'
            if not metrics.get(source):
                metrics[source] = [Mean()]
        return metrics


def preserve_interrupted_trials(job_dir, task_names):
    archive = ROOT/'artifacts/tb21_v29_20260915'/datetime.now(timezone.utc).strftime('interrupted-%Y%m%dT%H%M%SZ')
    moves = []
    for path in sorted(job_dir.iterdir()):
        if not path.is_dir() or path.name.split('__')[0] not in task_names:
            continue
        result = path/'result.json'
        if result.exists():
            data = json.loads(result.read_text())
            if (data.get('exception_info') or {}).get('exception_type') != 'CancelledError':
                continue
            reason = 'CancelledError'
        else:
            reason = 'initialization_interrupted_without_result'
        archive.mkdir(parents=True, exist_ok=True)
        destination = archive/path.name
        path.rename(destination)
        moves.append(dict(trial=path.name, reason=reason, archived_to=str(destination)))
    if moves:
        (archive/'manifest.json').write_text(json.dumps(moves,indent=2)+'\n')
    return moves


async def run(resume=False):
    config = JobConfig.model_validate_json((ROOT/'configs/artifact_mcmc_v29_factorial_8gpu.json').read_text())
    manifest = json.loads((ROOT/'configs/artifact_mcmc_v29_factorial_manifest.json').read_text())
    job_dir = config.jobs_dir/config.job_name
    if resume:
        moves = preserve_interrupted_trials(job_dir, manifest['task_names'])
        print(json.dumps(dict(preserved_interrupted_trials=moves)), flush=True)
    EnvironmentFactory.run_preflight(type=config.environment.type,
                                    import_path=config.environment.import_path)
    job = await ExplicitSourceJob.create(config)
    print(json.dumps(dict(planned_trials=len(job),
                          metrics={key:len(value) for key,value in job._metrics.items()})),flush=True)
    await job.run()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    asyncio.run(run(args.resume))
