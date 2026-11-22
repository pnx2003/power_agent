"""Execute one fresh matched SkillsBench arm, with its frozen sampling source."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    spec=json.loads(args.job.read_text())
    qualification=ROOT/'artifacts/paper_skills_round458_20261101/qualification_policy_round460.json'
    if qualification.exists() and spec['phase']!='pilot':
        config=json.loads(qualification.read_text())
        tag='qwen35' if '3.5-' in spec['model'] else 'qwen36'
        previous='pilot' if spec['phase']=='confirmation' else 'confirmation'
        gates=Path(config['root'])/'gates'/tag
        # Running controllers may still hold the former, weaker gate in
        # memory. Enforce the complete ablation comparison at actor admission.
        while True:
            paths=list(gates.glob('*/'+previous+'.json')) if spec.get('control') else [gates/spec['policy']/(previous+'.json')]
            results=[json.loads(p.read_text()) for p in paths if p.exists()]
            if any(g.get('passed') for g in results):break
            if results and all(g.get('complete') for g in results):
                folder=Path(spec['folder']);folder.mkdir(parents=True,exist_ok=True)
                (folder/'qualification_rejected_round460.json').write_text(json.dumps(dict(stage=previous,
                    reason='Candidate has not exceeded every matched base/static/ablation control.'),indent=2)+'\n')
                return
            time.sleep(30)
    from scripts import run_skills_resume_round389 as resume
    from power_agent import progress_sampling_round355 as sampling
    from power_agent.skills_recovery_round458 import install
    install(sampling)
    if spec['policy'].startswith('skills_anchor_'):
        from power_agent.skills_ablation_round417 import install as install_anchor
        install_anchor(sampling)
    if spec['policy'].startswith('skills_adapt_'):
        from power_agent.skills_adaptation_round428 import install as install_adapt
        install_adapt(sampling)
    runner=resume.runner;runner.R=Path(spec['campaign']);runner.MODEL=spec['model']
    runner.MODEL_PATH=Path('/cpfs01/models')/spec['model']
    folder=Path(spec['folder']);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import httpx
        for _ in range(60):
            try:
                reply=httpx.get(spec['endpoint']+'/model_info',trust_env=False,timeout=2)
                if reply.status_code==200:break
            except httpx.ConnectError:pass
            time.sleep(.5)
        runner.write(folder/'backend_metadata.json',runner.verify_endpoints([spec['endpoint']]))
        import scripts
        scripts.__path__=[str(runner.R/'gateway_source/scripts'),*scripts.__path__]
        options=SimpleNamespace(policy=spec['policy'],seed=spec['seed'],benchmark='skillsbench',
            gateway_port=spec['port'],concurrency=6,per_endpoint_cap=6)
        result=runner.gateway_benchmark(options,runner.read(runner.R/'plan.json'),folder,[spec['endpoint']])
        runner.write(folder/'terminal.json',result)
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
