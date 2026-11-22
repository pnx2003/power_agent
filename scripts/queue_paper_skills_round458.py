"""Keep six-request baseline/Skills lanes busy, promoting only validated arms."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import read,write,environment
from scripts.process_admission_round457 import admission_allowed
RUN=ROOT/'artifacts/paper_skills_round458_20261101'
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
PAPER=ROOT/'.venvs/paper_baselines_round401/bin/python'


def done(spec):
    folder=Path(spec['folder'])
    if spec.get('kind')=='skills' or spec.get('benchmark')=='skillsbench':
        rows={r['task'] for r in read(folder/'manifest.json').get('rows',[]) if r.get('valid')}
        return len(rows)>=spec['planned']
    if spec['benchmark']=='terminalbench':return read(folder/'terminal_scores.json').get('valid',0)>=spec['planned']
    state=read(folder/'status.json')
    return state.get('phase')=='finished' and state.get('completed_units',0)>=spec['planned']


def scores(spec):
    return {r['task']:r['reward'] for r in read(Path(spec['folder'])/'manifest.json').get('rows',[]) if r.get('valid')}


def skill_gates(reg):
    for tag in ['qwen35','qwen36']:
        model='Qwen/Qwen3.5-35B-A3B' if tag=='qwen35' else 'Qwen/Qwen3.6-35B-A3B'
        all_jobs=[j for j in reg['jobs'] if j['kind']=='skills' and j['model']==model]
        for phase,next_phase in [('pilot','confirmation'),('confirmation','full')]:
            jobs=[j for j in all_jobs if j['phase']==phase]
            controls=[j for j in jobs if j['control']]
            qualification=read(RUN/'qualification_policy_round460.json')
            if qualification.get('required'):
                extra=read(Path(qualification['root'])/'registration.json').get('jobs',[])
                controls += [j for j in extra if j['tag']==tag and j['phase']==phase]
                if not set(read(Path(qualification['root'])/'registration.json').get('ablations',[])) <= {j['policy'] for j in controls}:continue
            if not all(done(j) for j in controls):continue
            promoted=False
            for job in [j for j in jobs if not j['control']]:
                gate=RUN/tag/job['policy']/(next_phase+'_gate.json')
                if read(gate).get('passed'):promoted=True;continue
                if not done(job):continue
                candidate=scores(job)
                def stats(values):return dict(passed=sum(v==1 for v in values.values()),mean=sum(values.values())/len(values))
                values={'candidate':stats(candidate),**{c['policy']:stats(scores(c)) for c in controls}}
                c=values['candidate'];good=all(c['passed']>=v['passed'] and c['mean']>v['mean'] for k,v in values.items() if k!='candidate')
                write(gate,dict(at=time.time(),passed=good,stats=values,phase=phase,development_only=phase=='pilot',
                    rule='Mean reward above each fresh static/base control; full-pass count no lower; no hidden scores used by actor.'))
                promoted|=good
            if promoted:
                for job in [j for j in jobs if j['control']]:
                    write(RUN/tag/job['policy']/(next_phase+'_gate.json'),dict(passed=True,reason='Matched control for promoted candidate'))


def prepare_smokes(reg):
    import tomllib
    jobs=[];seen=set()
    for full in reg['jobs']:
        if full['kind']!='baseline':continue
        key=(full['policy'],full['benchmark'])
        if key in seen:continue
        seen.add(key);job=read(Path(full['spec']));bench=job['benchmark']
        if bench=='terminalbench':
            def duration(task):
                p=Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/task/'task.toml'
                return tomllib.loads(p.read_text()).get('agent',{}).get('timeout_sec',3600),task
            job['tasks']=sorted(job['tasks'],key=duration)[:1]
        elif bench=='skillsbench':
            templates={t['task']:t for t in read(RUN/'baseline/skills_template.json')}
            job['tasks']=sorted(job['tasks'],key=lambda t:(templates[t]['agent_timeout_sec'],t))[:1]
        else:
            path=ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
            job['tasks']=sorted(job['tasks'],key=lambda t:(len(read(path/t/'questions.json')),t))[:1]
        identifier=f'{bench}_{job["policy"]}_smoke';folder=RUN/'baseline/smoke'/identifier
        job.update(id=identifier,concurrency=1,environment_preparation_limit=1,port=31400+len(jobs),
            sentry_playbook_path=str(folder/'playbook.json'))
        path=folder/'job.json'
        if not path.exists():write(path,job)
        jobs.append(dict(id=identifier,kind='smoke',policy=job['policy'],benchmark=bench,spec=str(path),
            folder=str(folder),planned=len(job['tasks']),max_starts=2,phase='smoke'))
    write(RUN/'baseline/smoke_registration.json',dict(jobs=jobs,task_selection='Shortest public task agent budget / scenario length; no observed reward selection.'))
    return jobs


def main():
    reg=read(RUN/'registration.json');smokes=prepare_smokes(reg)
    env=environment();env.update(POWER_MAX_HOST_THREADS='6000',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1',
        TOKIO_WORKER_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    children={};starts={};exits={};services={}
    def spawn(identifier,command,log):
        with log.open('a') as stream:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,start_new_session=True)
        children[identifier]=child;starts[identifier]=starts.get(identifier,0)+1
        return child.pid
    services['lanes']=spawn('lanes',[str(PY),'-u',str(ROOT/'scripts/mixed_request_lanes_round458.py')],RUN/'lanes.log')
    services['session_audit']=spawn('session_audit',[str(PY),'-u',str(ROOT/'scripts/refresh_agentbay_keys_safe_round420.py')],RUN/'session_audit.log')
    services['embeddings']=spawn('embeddings',[str(PAPER),'-u',str(ROOT/'scripts/serve_baseline_embeddings_round401.py')],RUN/'embeddings.log')
    # Services are local children, so finish their startup before dispatching
    # arms that immediately verify the model or request embeddings.
    import urllib.request
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for endpoint in ['http://127.0.0.1:30801/model_info','http://127.0.0.1:19851/health']:
        for _ in range(180):
            try:
                with opener.open(endpoint,timeout=2) as reply:
                    if reply.status==200:break
            except OSError:pass
            time.sleep(1)
    while True:
        for identifier,child in list(children.items()):
            if child.poll() is not None:
                exits[identifier]=dict(at=time.time(),code=child.returncode);children.pop(identifier)
        skill_gates(reg)
        # Unit and adapter validation precede every official smoke/full arm.
        tests=read(RUN/'unit_validation.json').get('passed')
        if tests and 'adapter_validation' not in children and starts.get('adapter_validation',0)<2:
            prior=exits.get('adapter_validation',{})
            if not prior or time.time()-prior['at']>120:
                spawn('adapter_validation',[str(PAPER),'-u',str(ROOT/'scripts/validate_paper_adapters_round458.py')],RUN/'adapter_validation.log')
        active_specs={j['id']:j for j in reg['jobs']+smokes if j['id'] in children}
        for spec in smokes+sorted(reg['jobs'],key=lambda j:(j['phase']!='pilot',not j.get('control',False))):
            identifier=spec['id']
            if identifier in children or done(spec) or starts.get(identifier,0)>=spec.get('max_starts',2):continue
            if time.time()>reg['admission_deadline'] or not admission_allowed() or not tests:continue
            if identifier in exits and time.time()-exits[identifier]['at']<120:continue
            if spec['kind']=='skills':
                if spec.get('required_gate') and not read(Path(spec['required_gate'])).get('passed'):continue
                same=[j for j in active_specs.values() if j['kind']=='skills' and j['model']==spec['model']]
                if len(same)>=(10 if '3.5-' in spec['model'] else 4):continue
                command=[str(PY),'-u',str(ROOT/'scripts/run_skills_research_round458.py'),'--job',spec['spec']]
            else:
                adapter=read(RUN/'baseline/validation'/(spec['policy']+'_adapter.json'))
                if not adapter.get('passed'):continue
                if spec['kind']=='baseline':
                    smoke=next(j for j in smokes if j['benchmark']==spec['benchmark'] and j['policy']==spec['policy'])
                    if not done(smoke):continue
                    write(RUN/'baseline/validation'/f"{spec['policy']}_{spec['benchmark']}.json",dict(at=time.time(),passed=True,
                        unit_tests=True,real_model_adapter=True,official_smoke=smoke['folder'],smoke_valid_outcome=True))
                if sum(j['kind'] in ['baseline','smoke'] for j in active_specs.values())>=12:continue
                command=[str(PAPER),'-u',str(ROOT/'scripts/run_paper_repair_round458.py'),'--job',spec['spec']]
            spawn(identifier,command,RUN/(identifier+'.log'));active_specs[identifier]=spec
        write(RUN/'status.json',dict(at=time.time(),pid=os.getpid(),host=os.uname().nodename,services=services,
            active={k:v.pid for k,v in children.items()},starts=starts,exits=exits,
            completed=[j['id'] for j in reg['jobs']+smokes if done(j)],admission_deadline=reg['admission_deadline'],
            physical_lane_cap=6,host_combined_cap=12))
        time.sleep(15)


if __name__=='__main__':main()
