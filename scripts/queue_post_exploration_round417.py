"""After each host's Skills exploration: missing core ablations, then new diagnostics.

Existing result folders and coordinator locks are authoritative. Completed valid
trials, including zeros, are reused; live owners are never duplicated. Inference
may be on147/168 while those queue coordinators remain on the current machine.
"""
import argparse,fcntl,json,os,shutil,socket,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import queue_main_ablation_round404 as old
from scripts.queue_skills_tuning_round416 import read,write,REFERENCE,PYTHON,model_state,environment
from scripts.shared_endpoint_actor_reservations import process_live
from power_agent.skills_ablation_round417 import MODES
RUN=ROOT/'artifacts/post_exploration_round417_20261029'
ASSIGN={'local':MODES[:2],'147':MODES[4:],'168':MODES[2:4],'189':()}
ENDPOINTS={'local':'http://127.0.0.1:18600','147':'http://127.0.0.1:18647',
 '168':'http://127.0.0.1:18668','189':'http://127.0.0.1:18600'}


def prepare():
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (RUN/'registration.json').exists():return read(RUN/'registration.json')
        source=old.RUN/'node189/campaign'
        for kind in ['gateway_source','terminal_source']:
            shutil.copytree(source/kind,RUN/'source'/kind,symlinks=True,
                ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
            registry=RUN/'source'/kind/'scripts/shared_endpoint_actor_reservations.py'
            text=registry.read_text();start=text.index('CAP_CONFIG=');end=text.index('\n',start)
            registry.write_text(text[:start]+f'CAP_CONFIG=Path({str(RUN/"endpoint_capacity.json")!r})'+text[end:])
        write(RUN/'endpoint_capacity.json',{'endpoint_caps':{
            '127.0.0.1:18600':12,'127.0.0.1:18647':12,'127.0.0.1:18668':12,
            '109.22.128.147:18600':12,'109.22.128.168:18600':12}})
        original=read(REFERENCE/'plan.json');tasks=original['tasks']['skillsbench']
        template=read(REFERENCE/'skills_template.json')
        core=[j for j in read(old.RUN/'allocation.json')['jobs'] if j['priority']=='ablation']
        # Spread existing TB/Claw tails; Skills legacy ablations retain node189.
        reused={k:[] for k in ASSIGN}
        for j in core:
            if j['benchmark']=='skillsbench':role='189'
            elif j['benchmark']=='clawarena':role='local'
            else:role='147' if len(reused['147'])<=len(reused['168']) else '168'
            reused[role].append(j)
        roles={}
        for index,(role,modes) in enumerate(ASSIGN.items()):
            jobs=[]
            for i,mode in enumerate(modes):
                policy='skills_anchor_'+mode+'417'
                campaign=RUN/role/policy;campaign.mkdir(parents=True,exist_ok=True)
                for kind in ['gateway_source','terminal_source']:(campaign/kind).symlink_to(RUN/'source'/kind)
                for name in ['assets','inventory.json','environment_overrides_round390']:
                    if (REFERENCE/name).exists():(campaign/name).symlink_to(REFERENCE/name)
                plan=dict(original,tasks=dict(original['tasks'],skillsbench=tasks),
                    default_seed=333,method=policy,controls=[],automatic_replication=False)
                write(campaign/'plan.json',plan);write(campaign/'skills_template.json',template)
                jobs.append(dict(id=policy,policy=policy,mode=mode,benchmark='skillsbench',
                    campaign=str(campaign),seed=333,tasks=81,gateway_port=25000+index*20+i))
            roles[role]=dict(existing_core=reused[role],new_skills=jobs)
        registration=dict(created=time.time(),roles=roles,new_skills_groups=6,new_skills_trials=486,
            candidate='T0.8/presence0, expanded public-error and repetition triggers, adaptive recovery window2',
            design='Predeclared candidate diagnostics, not a claim that this is the winning or final main method.',
            priorities=['finish currently running exploration','missing TB/Claw/Skills core ablations and completions','six new Skills candidate diagnostics','optional independent seeds'],
            reuse='Original frozen methods/results used for historical core ablations; new candidate diagnostics kept separate.',
            unchanged=['official tasks','prompts','tools','budgets','scoring'],physical_request_cap=12)
        write(RUN/'registration.json',registration);return registration


def new_result(job):
    folder=Path(job['campaign'])/'jobs'/f'skillsbench_{job["policy"]}_s333'
    rows=read(folder/'manifest.json').get('rows',[])
    return sum(bool(r.get('valid')) for r in rows)


def finished(role):
    registration=prepare();lane=registration['roles'][role]
    return all(old.complete(j) for j in lane['existing_core']) and all(new_result(j)==81 for j in lane['new_skills'])


def command(role,job,is_new):
    endpoint=ENDPOINTS[role]
    if not is_new:
        cmd=old.command(job,endpoint)
        cmd[cmd.index('--gateway-port')+1]=str(25200+list(ASSIGN).index(role)*30+
            next(i for i,j in enumerate(prepare()['roles'][role]['existing_core']) if j['id']==job['id']))
        return cmd
    return [str(PYTHON),'-u',str(ROOT/'scripts/run_skills_ablation_round417.py'),
        '--campaign',job['campaign'],'--policy',job['policy'],'--seed','333',
        '--endpoint',endpoint,'--gateway-port',str(job['gateway_port']),'--concurrency','12']


def run(role):
    registration=prepare();directory=RUN/role;directory.mkdir(parents=True,exist_ok=True)
    with (directory/'queue.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        active=None;last={}
        while True:
            if active and not process_live(active['pid']):last[active['id']]=time.time();active=None
            lane=registration['roles'][role]
            old_pending=[j for j in lane['existing_core'] if not old.complete(j)]
            new_pending=[j for j in lane['new_skills'] if new_result(j)<81]
            status=dict(at=time.time(),pid=os.getpid(),host=socket.gethostname(),
                phase='finished' if not old_pending and not new_pending else 'running',
                active=active,pending_existing=[j['id'] for j in old_pending],
                new_skills=[dict(id=j['id'],valid=new_result(j),planned=81) for j in lane['new_skills']])
            write(directory/'status.json',status)
            if status['phase']=='finished':return
            if active is None and model_state(ENDPOINTS[role])['ready']:
                # Existing groups already owned elsewhere are left to finish;
                # independent new diagnostics may use free request slots.
                available=[(j,False) for j in old_pending if not old.job_busy(j)]
                available += [(j,True) for j in new_pending]
                for job,is_new in available:
                    if time.time()-last.get(job['id'],0)<120:continue
                    # New runs use the same per-job lock as their official harness.
                    if is_new:
                        folder=Path(job['campaign'])/'jobs'/f'skillsbench_{job["policy"]}_s333';folder.mkdir(parents=True,exist_ok=True)
                        with (folder/'coordinator.lock').open('a') as joblock:
                            try:fcntl.flock(joblock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            except BlockingIOError:continue
                    with (directory/(job['id']+'.log')).open('a') as log:
                        child=subprocess.Popen(command(role,job,is_new),cwd=ROOT,env=environment(),
                            stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
                    active=dict(id=job['id'],pid=child.pid,new_skills=is_new);break
            time.sleep(20)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=list(ASSIGN));parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare:print(json.dumps(prepare(),ensure_ascii=False))
    elif args.role:run(args.role)
    else:parser.error('--role required')
