"""Separate paired pilot of one official audio scenario with a Gemma omni pool."""
import fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write,environment
RUN=ROOT/'artifacts/gemma_audio_round421_20261030'
CAMPAIGN=RUN/'campaign'
REFERENCE=ROOT/'artifacts/skills_resume_round389_20261027/local'
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
SCENARIO='s_ab_test_postmortem'


def prepare():
    CAMPAIGN.mkdir(parents=True,exist_ok=True)
    if (CAMPAIGN/'registration.json').exists():return
    for source in ['gateway_source','terminal_source']:
        shutil.copytree(REFERENCE/source,CAMPAIGN/source,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
    for item in ['assets','inventory.json']:(CAMPAIGN/item).symlink_to(REFERENCE/item)
    plan=read(REFERENCE/'plan.json');plan.update(tasks=dict(plan['tasks'],clawarena=[SCENARIO]),default_seed=111,automatic_replication=False)
    write(CAMPAIGN/'plan.json',plan);write(CAMPAIGN/'endpoint_capacity.json',dict(endpoint_caps={'127.0.0.1:18600':12}))
    import yaml
    template=CAMPAIGN/'claw_template/thought05';template.mkdir(parents=True,exist_ok=True)
    old=ROOT/'artifacts/clawarena_team_method_round325_20261021/thought05'
    config=yaml.safe_load((old/'config.yaml').read_text())
    config['model_pool']['omni']=dict(provider='openai_compat',model_id='gemma-4-e2b-it-audio',
        api_base='http://127.0.0.1:18902/v1',api_key='EMPTY',name='gemma-4-e2b-audio-specialist',
        modalities={'text':True,'audio':4},max_tokens=24000,temperature=.6)
    config['paths']['concurrency']=1
    (template/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    shutil.copyfile(old/'main_model.json',template/'main_model.json')
    write(CAMPAIGN/'registration.json',dict(at=time.time(),scenario=SCENARIO,seed=111,
        policies=['fixed_base','ablate_error_types'],rounds_per_arm=6,
        main='Qwen3.5 frozen original base / selected recovery method',audio_worker='google/gemma-4-E2B-it',
        audio_transport='Full recording retained as consecutive <=29s segments in one request',
        scoring='Official ClawArena-Team scorer; separate audio pilot, never merged into historical19-scenario results',
        prompts_tools_budgets_unchanged=True,shared_audio_pool_in_both_arms=True))


def main():
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'pilot_queue.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        prepare()
        probe=read(RUN/'probe_result.json')
        if not probe.get('passed'):
            write(RUN/'pilot_status.json',dict(at=time.time(),phase='waiting_for_audio_and_tool_probe',registration=str(CAMPAIGN/'registration.json')))
            return
        active=None
        for index,policy in enumerate(['fixed_base','ablate_error_types']):
            folder=CAMPAIGN/'jobs'/f'clawarena_{policy}_s111'
            result=read(folder/'terminal.json')
            if result.get('phase')=='finished':continue
            env=environment()
            command=[str(PY),'-u',str(ROOT/'scripts/run_qwen36_progress_round378.py'),
                '--model','Qwen/Qwen3.5-35B-A3B','--run-dir',str(CAMPAIGN),'--benchmark','clawarena',
                '--policy',policy,'--seed','111','--endpoints','http://127.0.0.1:18600',
                '--concurrency','1','--per-endpoint-cap','12','--gateway-port',str(25420+index)]
            with (RUN/(policy+'.log')).open('a') as log:
                active=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            while active.poll() is None:
                write(RUN/'pilot_status.json',dict(at=time.time(),phase='running',policy=policy,pid=active.pid,scenario=SCENARIO,
                    progress=read(folder/'progress.json')))
                time.sleep(20)
            result=read(folder/'terminal.json')
            if result.get('phase')!='finished':
                write(RUN/'pilot_status.json',dict(at=time.time(),phase='needs_attention',policy=policy,exit_code=active.returncode,result=result));return
        write(RUN/'pilot_status.json',dict(at=time.time(),phase='finished',scenario=SCENARIO,policies=2,rounds_per_policy=6))
if __name__=='__main__':main()
