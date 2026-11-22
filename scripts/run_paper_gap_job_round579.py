"""Use existing official runners with explicit destinations and retained budgets."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

R = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(R))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', type=Path, required=True)
    args = p.parse_args()
    job = json.loads(args.job.read_text())
    for key in list(os.environ):
        if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
            os.environ.pop(key)
    os.environ.update(POWER_ADMISSION_ROOT_PID=str(os.getpid()), RESEARCH_BACKGROUND_JOB='1',
                     OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                     AGENTBAY_LOG_LEVEL='CRITICAL', SKILLSBENCH_SERVED_MODEL=job['served_model'])
    if job['benchmark'] == 'terminalbench':
        from scripts import run_paper_baselines_round402 as common
        from scripts import run_terminal_research_round335 as runner
        from power_agent import experiment_priority_round376 as priority
        from power_agent.recovery_endpoints_round407 import ready_backends
        folder = args.job.parent
        common.PY = R/'.venvs/paper_baselines_round401/bin/python'
        common.RUN = folder
        common.freeze = lambda *_args, **_kwargs: Path(job['source_snapshot'])
        runner.TB_PYTHON = common.PY
        runner.ready_states = lambda: ready_backends(job)
        priority.defer = lambda *_args, **_kwargs: False
        with (folder/'coordinator.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if job['policy'] == 'sentinel_author':
                result = common.terminal(job, folder)
            else:
                original = runner.build_config
                def build(*values):
                    config = original(*values)
                    config['agent']['kwargs']['routing_ablation579'] = job['routing_ablation579']
                    return config
                runner.build_config = build
                result = runner.run_job(folder, job, common.environment(job), {})
            common.write(folder/'status.json', result)
        return
    if job['benchmark'] == 'clawarena_audio':
        source = (R/'scripts/run_audio_completion_round552.py').read_text()
        source = source.replace("ROOT/'scripts/experiment_gateway_round552.py'", "ROOT/'scripts/experiment_gateway_round579.py'" if job.get('routing_ablation579') else "ROOT/'scripts/experiment_gateway_round509.py'")
        source = source.replace("ROOT/'artifacts/completion_rebalance_round433_20261031/audio_campaign/claw_template/thought05'", "Path(job['claw_template_source579'])")
        source = source.replace("read(RUN.parent/'qwen_gemma_rebalance_round478_20261101/gemma/validated_omni_config.json')", "dict(config['model_pool']['omni'])")
        exec(compile(source, str(R/'scripts/run_audio_completion_round552.py'), 'exec'),
             dict(__name__='__main__', __file__=str(R/'scripts/run_audio_completion_round552.py')))
        return
    import runpy
    runpy.run_path(str(R/'scripts/run_experiment_job_round509.py'), run_name='__main__')


if __name__ == '__main__':
    main()
