"""Run original DeepSWE v1.1 verification in separate AgentBay containers."""
import asyncio, json, os, sys, time
from pathlib import Path
R = Path('/cpfs01/pnx/power_agent')
D = R/'artifacts/new_benchmarks_round537_20261106'
sys.path.insert(0,str(R))

def save(value):
    p=D/'deepswe_smoke.json'; t=p.with_suffix('.tmp')
    t.write_text(json.dumps(dict(at=time.time(),**value),indent=2)); t.replace(p)

async def main():
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
    from loguru import logger
    logger.remove()
    from power_agent.agentbay_key_pool_round395 import install,PRIVATE
    install()
    os.environ['AGENTBAY_API_KEY']=json.loads(PRIVATE.read_text())['keys'][0]
    from pier.models.trial.config import TrialConfig
    from pier.trial.trial import Trial
    session=json.loads((D/'probe_session.json').read_text())['session_id']
    rows=[]
    attempt_dir=D/'infra_trials'/str(time.time_ns())
    for label,agent in [('noop',{'import_path':'power_agent.pier_agentbay_round537:NoOpAgent'}),('oracle',{'name':'oracle'})]:
        save(dict(phase=label+'_running',results=rows))
        cfg=TrialConfig.model_validate(dict(task={'path':str(R/'third_party/deep-swe/tasks/abs-stepped-slices')},
            trial_name='deepswe_'+label+'_537',trials_dir=str(attempt_dir),agent=agent,
            environment={'import_path':'power_agent.pier_agentbay_round537:DeepSWEEnvironment',
                         'kwargs':{'existing_session_id':session}}))
        trial=await Trial.create(cfg)
        result=await trial.run()
        value=json.loads(result.model_dump_json()); (D/('deepswe_'+label+'_result.json')).write_text(json.dumps(value,indent=2))
        row=dict(label=label,rewards=value.get('verifier_result'),exception=value.get('exception_info'))
        rows.append(row)
        save(dict(phase=label+'_finished',results=rows))
        if value.get('exception_info'):
            save(dict(phase='infrastructure_failed',results=rows));return
    valid=(rows[0]['rewards'] or {}).get('rewards',{}).get('reward')==0 and (rows[1]['rewards'] or {}).get('rewards',{}).get('reward')==1
    save(dict(phase='ready' if valid else 'evaluator_check_failed',results=rows))

if __name__=='__main__':asyncio.run(main())
