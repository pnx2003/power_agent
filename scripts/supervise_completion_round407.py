"""Keep the completion queues and mixed 168 tasks alive without duplicate writers."""
import fcntl,json,os,sys
from pathlib import Path
import subprocess,time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RUN=ROOT/'artifacts/urgent_completion_round407_20261029'
PY='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'

def live_args():
    rows=[]
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=proc.read_bytes().split(b'\0')
        except OSError:continue
        if args and args[0]:rows.append(args)
    return rows

def main():
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last={}
        while True:
            processes=live_args();tasks=[]
            for script,python,extra in [
                ('queue_skills_completion_round407.py',PY,[]),
                ('refresh_agentbay_keys_safe_round420.py',str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),[]),
                ('queue_paper_baselines_round402.py','/tmp/power-agent-paper-env401/bin/python',['--run']),
                ('queue_glm_benchmarks_round403.py','/tmp/power-agent-paper-env401/bin/python',['--run'])]:
                exists=any(any(a.endswith(('/'+script).encode()) for a in args) and all(x.encode() in args for x in extra) for args in processes)
                if script=='queue_skills_completion_round407.py' and (RUN/'skills_status.json').exists():
                    stats=json.loads((RUN/'skills_status.json').read_text()).get('jobs',[])
                    exists=exists or bool(stats and all(j['valid']==81 for j in stats))
                if script=='queue_glm_benchmarks_round403.py':
                    status=ROOT/'artifacts/glm_baselines_round403_20261027/queue_status.json'
                    if status.exists():
                        state=json.loads(status.read_text())
                        plan=json.loads((ROOT/'artifacts/glm_baselines_round403_20261027/plan.json').read_text())
                        exists=exists or len(state.get('finished',[]))==len(plan['jobs'])
                tasks.append(dict(id=script,exists=exists,command=[python,'-u',str(ROOT/'scripts'/script),*extra]))
            # Ephemeral services keep stable local aliases, allowing native
            # trials to fall back without restarting their environment.
            temporary=ROOT/'artifacts/temporary_qwen_round415_20261029/routing.json'
            if temporary.exists():
                for host,port in [('147',18647),('168',18668)]:
                    exists=any(any(a.endswith(b'/temporary_qwen_proxy_round415.py') for a in args)
                        and str(port).encode() in args for args in processes)
                    tasks.append(dict(id='temporary_proxy_'+host,exists=exists,command=[
                        str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',
                        str(ROOT/'scripts/temporary_qwen_proxy_round415.py'),'--preferred',
                        'http://109.22.128.'+host+':18600','--port',str(port)]))
            anchor=ROOT/'artifacts/skills_anchor_round414_20261029'
            if (anchor/'registration.json').exists():
                finished=(anchor/'status.json').exists() and json.loads((anchor/'status.json').read_text()).get('phase')=='finished'
                exists=finished or any(any(a.endswith(b'/queue_skills_anchor_round414.py') for a in args) for args in processes)
                tasks.append(dict(id='skills_anchor414',exists=exists,command=[
                    str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',
                    str(ROOT/'scripts/queue_skills_anchor_round414.py')]))
            tuning=ROOT/'artifacts/skills_tuning_round416_20261029'
            if (tuning/'registration.json').exists():
                for role in ['local','147','168']:
                    status=tuning/role/'status.json'
                    complete=status.exists() and json.loads(status.read_text()).get('phase') in ['finished','budget_complete']
                    exists=complete or any(any(a.endswith(b'/queue_skills_tuning_round416.py') for a in args)
                        and b'--role' in args and args[args.index(b'--role')+1]==role.encode() for args in processes)
                    tasks.append(dict(id='skills_tuning416_'+role,exists=exists,command=[
                        str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',
                        str(ROOT/'scripts/queue_skills_tuning_round416.py'),'--role',role]))
            refill=ROOT/'artifacts/remote_refill_round420_20261030/config.json'
            if refill.exists():
                for role in json.loads(refill.read_text()).get('roles',[]):
                    status=refill.parent/role/'status.json'
                    finished=status.exists() and json.loads(status.read_text()).get('phase')=='finished'
                    exists=finished or any(any(a.endswith(b'/queue_remote_refill_round420.py') for a in args)
                        and b'--role' in args and args[args.index(b'--role')+1]==role.encode() for args in processes)
                    tasks.append(dict(id='remote_refill420_'+role,exists=exists,command=[
                        str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',
                        str(ROOT/'scripts/queue_remote_refill_round420.py'),'--role',role]))
            mixed_audio=ROOT/'artifacts/mixed_audio_round422_20261030/registration.json'
            if mixed_audio.exists():
                for role in ['147','168']:
                    status=mixed_audio.parent/role/'status.json'
                    finished=status.exists() and json.loads(status.read_text()).get('phase')=='finished'
                    exists=finished or any(any(a.endswith(b'/queue_mixed_audio_round422.py') for a in args)
                        and b'--role' in args and args[args.index(b'--role')+1]==role.encode() for args in processes)
                    tasks.append(dict(id='mixed_audio422_'+role,exists=exists,command=[
                        str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',
                        str(ROOT/'scripts/queue_mixed_audio_round422.py'),'--role',role]))
            if (ROOT/'artifacts/skills_environment_round425_20261030/launch.json').exists():
                exists=any(any(a.endswith(b'/deploy_skills_prewarm_round425.py') for a in args)
                    and b'--watch' in args for args in processes)
                tasks.append(dict(id='skills_environment425',exists=exists,command=[
                    str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',
                    str(ROOT/'scripts/deploy_skills_prewarm_round425.py'),'--watch']))
            # Resume each mixed group from its original artifacts if its own
            # coordinator dies. Existing local or remote owners keep their lock.
            mixed=[('local','terminalbench','ablate_tb_no_loop404',8,'http://127.0.0.1:18600',21310),
                ('local','terminalbench','ablate_tb_no_adaptive404',8,'http://127.0.0.1:18600',21311),
                ('local','clawarena','ablate_claw_no_adaptive404',4,'http://127.0.0.1:18600',21312),
                ('local','terminalbench','ablate_tb_no_error_trigger404',12,'http://127.0.0.1:18600',21320),
                ('node189','clawarena','ablate_claw_no_loop404',6,'http://127.0.0.1:18600',21321)]
            for role,bench,policy,count,endpoint,port in mixed:
                from power_agent.experiment_priority_round428 import managed
                if managed(policy):
                    continue
                campaign=ROOT/'artifacts/main_ablation_round404_20261027'/role/'campaign'
                folder=campaign/'jobs'/f'{bench}_{policy}_s111'
                p=folder/('terminal_scores.json' if bench=='terminalbench' else 'terminal.json')
                result=json.loads(p.read_text()) if p.exists() else {}
                complete=result.get('valid',0)==89 if bench=='terminalbench' else result.get('phase')=='finished'
                busy=False;lockpath=folder/'coordinator.lock'
                if lockpath.exists():
                    with lockpath.open('a') as joblock:
                        try:fcntl.flock(joblock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:busy=True
                command=[str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',str(ROOT/'scripts/run_main_ablation_round404.py'),
                    '--model','Qwen/Qwen3.5-35B-A3B','--run-dir',str(campaign),'--benchmark',bench,'--policy',policy,
                    '--seed','111','--endpoints',endpoint,'--concurrency',str(count),
                    '--per-endpoint-cap','12','--gateway-port',str(port)]
                tasks.append(dict(id=policy,exists=busy or complete,command=command,mixed=True))
            for task in tasks:
                if task['exists'] or time.time()-last.get(task['id'],0)<60:continue
                env=dict(os.environ)
                if task.get('mixed'):env.update(AGENTBAY_KEY_IDS='600b0c,580916,798cc7',AGENTBAY_KEY_SOFT_CAP='64',PAPER_BASELINES_ACTIVE_QUEUE='round402')
                with (RUN/(task['id']+'.supervised.log')).open('a') as log:
                    child=subprocess.Popen(task['command'],cwd=ROOT,env=env,stdout=log,stderr=log,
                        stdin=subprocess.DEVNULL,start_new_session=True)
                last[task['id']]=time.time();print('RESTART',task['id'],child.pid,flush=True)
            (RUN/'supervisor_status.json').write_text(json.dumps(dict(at=time.time(),pid=os.getpid(),
                queues=[dict(id=t['id'],alive_or_complete=t['exists']) for t in tasks]),indent=2))
            time.sleep(20)

if __name__=='__main__':main()
