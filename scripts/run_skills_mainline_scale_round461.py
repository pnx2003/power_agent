"""Execute one frozen, matched Skills arm on a distributed coordinator."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);args=p.parse_args();j=json.loads(args.job.read_text())
    if j.get('warm_pool_only'):
        import os
        os.environ['SKILLSBENCH_VM_REUSE_ONLY']='1'
    for prerequisite in j.get('wait_for_jobs', []):
        path=Path(prerequisite['folder'])/'manifest.json'
        while True:
            rows=json.loads(path.read_text()).get('rows',[]) if path.exists() else []
            if sum(bool(r.get('valid')) for r in rows)>=prerequisite['planned']:break
            time.sleep(20)
    from scripts import run_skills_resume_round389 as resume
    from power_agent import progress_sampling_round355 as sampling
    from power_agent.skills_mainline_scale_round461 import install,add_ablations,CONFIGS
    for name in list(CONFIGS):
        if name.endswith('461'):add_ablations(name)
    install(sampling)
    from power_agent.skills_ablation_round417 import install as anchor
    from power_agent.skills_adaptation_round428 import install as adapt
    anchor(sampling);adapt(sampling)
    runner=resume.runner;runner.R=Path(j['campaign']);runner.MODEL=j['model'];runner.MODEL_PATH=Path('/cpfs01/models')/j['model']
    folder=Path(j['folder']);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        endpoints=j.get('endpoints',[j['endpoint']])
        runner.write(folder/'backend_metadata.json',runner.verify_endpoints(endpoints))
        import scripts
        scripts.__path__=[str(runner.R/'gateway_source/scripts'),*scripts.__path__]
        options=SimpleNamespace(policy=j['policy'],seed=j['seed'],benchmark='skillsbench',gateway_port=j['port'],concurrency=6,per_endpoint_cap=6)
        result=runner.gateway_benchmark(options,runner.read(runner.R/'plan.json'),folder,endpoints)
        runner.write(folder/'terminal.json',result)
if __name__=='__main__':main()
