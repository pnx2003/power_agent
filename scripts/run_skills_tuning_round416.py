"""Run one frozen SkillsBench block on its explicitly assigned model service."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--policy', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--gateway-port', type=int, required=True)
    parser.add_argument('--concurrency', type=int, default=6)
    parser.add_argument('--profile-family', choices=['416', '428', '435', '445', '455'], default='416')
    args = parser.parse_args()
    # Import the unchanged coordinator, with its infrastructure-only resume hook.
    from scripts import run_skills_resume_round389 as resume
    from power_agent import progress_sampling_round355 as sampling
    if args.profile_family == '455':
        from power_agent.skills_mainline_round455 import install
    elif args.profile_family == '445':
        from power_agent.skills_guarded_recovery_round445 import install
    elif args.profile_family == '435':
        from power_agent.skills_mild_recovery_round435 import install
    elif args.profile_family == '428':
        from power_agent.skills_adaptation_round428 import install
    else:
        from power_agent.skills_tuning_round416 import install
    install(sampling)
    runner = resume.runner
    runner.R = args.campaign.resolve()
    runner.MODEL = 'Qwen/Qwen3.5-35B-A3B'
    runner.MODEL_PATH = Path('/cpfs01/models') / runner.MODEL
    plan = runner.read(runner.R / 'plan.json')
    folder = runner.R / 'jobs' / f'skillsbench_{args.policy}_s{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Direct endpoints are intentional: do not apply the obsolete-host
        # rewrite in the older CLI, or silently move a remote arm to local.
        runner.write(folder / 'backend_metadata.json', runner.verify_endpoints([args.endpoint]))
        import scripts
        scripts.__path__ = [str(runner.R / 'gateway_source/scripts'), *scripts.__path__]
        options = SimpleNamespace(policy=args.policy, seed=args.seed,
            benchmark='skillsbench', gateway_port=args.gateway_port,
            concurrency=args.concurrency, per_endpoint_cap=12)
        result = runner.gateway_benchmark(options, plan, folder, [args.endpoint])
        runner.write(folder / 'terminal.json', result)
        print(json.dumps(result), flush=True)
        return 0 if result['phase'] == 'finished' else 1


if __name__ == '__main__':
    raise SystemExit(main())
