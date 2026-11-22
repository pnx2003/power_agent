"""Run the predeclared main-method ablations on an explicit local Qwen server."""
import copy
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_qwen36_progress_round378 as runner
from power_agent import progress_sampling_round355 as progress
from power_agent.main_experiment_components_round404 import install,POLICIES

install(progress)
runner.POLICIES=(*runner.POLICIES,*POLICIES)
original_prepare=runner.prepare
original_gateway_benchmark=runner.gateway_benchmark


def option(name):
    return sys.argv[sys.argv.index(name)+1] if name in sys.argv else None


def prepare():
    plan=original_prepare()
    patch_marker=runner.R/'transport_ready_round404.json'
    if not patch_marker.exists():
        for kind in ['terminal_source','gateway_source']:
            source=runner.R/kind
            for filename in ['main_experiment_components_round404.py','agentbay_key_pool_round395.py',
                'tb21_cached_image_round396.py','skills_cached_image_round394.py']:
                shutil.copyfile(ROOT/'power_agent'/filename,source/'power_agent'/filename)
            module=source/'power_agent/progress_sampling_round355.py'
            module.write_text(module.read_text()+'\n# Frozen main-method component study round404\n'
                'import sys as _sys404\n'
                'from power_agent.main_experiment_components_round404 import install as _install404\n'
                '_install404(_sys404.modules[__name__])\n')
            # Network/image fixes only; the benchmark payload and method stay frozen.
            for filename in ['run_skillsbench_retry_round315.py','run_skillsbench_official_round310.py',
                             'run_skillsbench_corrected_round312.py']:
                target=source/'scripts'/filename
                if target.exists():
                    text=(ROOT/'scripts'/filename).read_text()
                    text=text.replace('sys.path.insert(0,str(ROOT))',
                        'sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
                    target.write_text(text)
            entry=source/'scripts/terminal_trial_entry_round335.py'
            if entry.exists():
                text=entry.read_text().replace('from power_agent.publication_trace_round186 import',
                    'from power_agent.agentbay_key_pool_round395 import install as _pool404\n_pool404()\n'
                    'from power_agent.publication_trace_round186 import')
                entry.write_text(text)
        overrides=ROOT/'artifacts/skills_resume_round389_20261027/local/environment_overrides_round390'
        if overrides.exists():
            helper=runner.R/'gateway_source/scripts/run_research_supplement_round326.py'
            text=helper.read_text().replace("ASSETS/'environment_overrides_round320'",repr(str(overrides)))
            helper.write_text(text)
        runner.write(patch_marker,dict(transport_only=True,images=['imgc-0a9mg5mbmb15pawcw','imgc-0ab5te9uyhwdo7lfe']))
    # Optional missing-only completion of the historical base, in its own folder.
    subset=os.environ.get('MAIN404_TASK_SUBSET')
    if subset:
        plan=copy.deepcopy(plan)
        plan['tasks'][option('--benchmark')]=json.loads(Path(subset).read_text())
    return plan


def terminalbench(args,plan,folder,endpoints):
    from scripts import run_terminal_research_round335 as native
    from power_agent import experiment_priority_round376 as priority
    priority.defer=lambda *a,**k:False
    native.ready_states=lambda:endpoints
    job=dict(id=folder.name,benchmark='terminalbench',policy=args.policy,seed=args.seed,
        tasks=plan['tasks']['terminalbench'],source_snapshot=str(runner.R/'terminal_source'),
        agent_import_path='power_agent.tb21_registered_sampling_round335:RegisteredTerminalAgent'
            if args.policy=='fixed_base' else 'power_agent.tb21_progress_sampling_round355:ProgressSamplingAgent',
        native_request_slot_admission=True,live_trial_limit=args.concurrency,
        per_backend_live_trial_limit=args.per_endpoint_cap,attempt_limit=3,
        preloaded_image_tasks=json.loads((ROOT/'artifacts/tb_image_probe_round396.json').read_text())['coverage']['covered'])
    manifest_path=folder/'terminal_manifest.json'
    if manifest_path.exists():
        from power_agent.qwen_two_node_round411 import retired
        rows=json.loads(manifest_path.read_text())['rows']
        # A retired backend's interrupted attempts do not consume recovery
        # attempts. The harness still selects the first valid score, including 0.
        offsets={task:sum(r['task']==task and retired(r.get('endpoint','')) for r in rows)
                 for task in job['tasks']}
        if any(offsets.values()):job['unstarted_attempt_offsets']=offsets
    runner.write(folder/'job.json',job)
    return native.run_job(folder,job,dict(runner.environment(),RESEARCH_BACKGROUND_JOB='1'),{})


runner.prepare=prepare
runner.terminalbench=terminalbench


def gateway_benchmark(args,plan,folder,endpoints):
    if args.benchmark=='skillsbench':
        # A previous batch may have ended before admitting any worker (for
        # example under the retired primary-priority gate). Resume missing
        # infrastructure outcomes while preserving every valid score.
        manifest_path=folder/'manifest.json'
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text())
            for row in manifest['rows']:
                if not row.get('valid') and row.get('phase') in ('terminal','infrastructure_error'):
                    row.update(phase='queued',error=None,
                        attempt_limit=len(row.get('attempts',[]))+2)
            runner.write(manifest_path,manifest)
        with socket.socket() as stream:present=stream.connect_ex(('127.0.0.1',18844))==0
        if not present:
            with (runner.R/'download_proxy_round404.log').open('a') as log:
                proxy=subprocess.Popen([runner.GATEWAY_PYTHON,str(ROOT/'scripts/main_download_proxy_round404.py'),
                    '--cache-dir',str(runner.R/'download_cache_round404')],cwd=ROOT,
                    env=runner.environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    start_new_session=True)
            from scripts.background_processes_round457 import track
            track(proxy)
            for _ in range(120):
                with socket.socket() as stream:ready=stream.connect_ex(('127.0.0.1',18844))==0
                if ready:break
                if proxy.poll() is not None:raise RuntimeError('Node asset proxy failed; see download_proxy_round404.log')
                time.sleep(.5)
            else:raise RuntimeError('Node asset proxy startup timed out')
    return original_gateway_benchmark(args,plan,folder,endpoints)


runner.gateway_benchmark=gateway_benchmark
if __name__=='__main__':
    # Gateway/Skills controllers need the existing Claw runtime dependencies.
    if option('--benchmark') in ['skillsbench','clawarena'] and sys.executable!=runner.GATEWAY_PYTHON:
        os.execve(runner.GATEWAY_PYTHON,[runner.GATEWAY_PYTHON,__file__,*sys.argv[1:]],dict(os.environ))
    runner.main()
