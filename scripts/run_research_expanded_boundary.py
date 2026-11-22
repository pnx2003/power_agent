"""Matched multi-seed development trials on newly authorized inference hosts."""
import asyncio
import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from harbor.models.job.config import JobConfig
from scripts.run_tb21_v79_sampling import ROOT, RUNNER, alive
from scripts.run_research_action_boundary_mh import SOURCE, collect
from scripts.probe_action_boundary_value_mh import probe
from power_agent.safe_transport_action_mh import SafeActionBoundaryValueMH

MANIFEST = ROOT/'artifacts/research_expanded_boundary_launch_20261011.json'
HOSTS = (153, 148, 157, 161)
ARMS = ('boundary_value', 'boundary_neutral', 'guide', 'base')
TASKS = ('query-optimize', 'financial-document-processor',
         'filter-js-from-html', 'nginx-request-logging')
MARKER = b'scripts.run_research_expanded_boundary'
NEUTRAL_MATES=dict(boundary_neutral='boundary_value',reference_neutral='reference_value',
    component_neutral='component_value',delayed_neutral='delayed_value',context_neutral='context_value',
    pair_neutral='pair_value',guided_pair_neutral='guided_pair_value')


def pending_order(m):
    key=lambda c:(c.get('model_name'),c['host'],c['task'],c['seed'])
    started={(c['arm'],key(c)) for c in m['cells'] if c.get('pid') and c['arm'] in NEUTRAL_MATES.values()}
    started_keys={k for _,k in started}
    def priority(c):
        if c['arm'] in NEUTRAL_MATES and (NEUTRAL_MATES[c['arm']],key(c)) in started:return 0
        if c['arm']=='guide' and key(c) in started_keys:return 1
        return 2
    # Complete the already-started paired design before filling new variants.
    # Neither priorities nor tie order use a verifier reward.
    return sorted(m['cells'],key=priority)


def save(m):
    p = MANIFEST.with_suffix('.tmp')
    p.write_text(json.dumps(m, indent=2)+'\n'); p.replace(MANIFEST)


def prepare():
    if MANIFEST.exists():
        m=json.loads(MANIFEST.read_text())
        # Resume the recorded allocation, including slots shared with SkillsBench.
        # Allocation changes are explicit manifest mutations, not startup defaults.
        m.setdefault('concurrency_per_host',4)
        m.setdefault('concurrency_by_host',
            {str(host):m['concurrency_per_host'] for host in HOSTS})
        if 'base' not in m['arms']:
            bases=[]
            for guide in m['cells']:
                if guide['arm']!='guide':continue
                cfg=json.loads(Path(guide['config']).read_text())
                name=cfg['job_name'].replace('-guide-', '-base-')
                cfg['job_name']=name
                actor=cfg['agents'][0];actor.update(name='base',concurrency_group=name)
                actor['kwargs']['experience_use_guide']=False
                JobConfig.model_validate(cfg)
                path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
                cell=dict(guide);cell.update(arm='base',config=str(path),job=str(ROOT/'jobs'/name),
                    log=str(ROOT/'logs'/f'{name}.log'),status='prepared',pid=None)
                for key in ('result','launched_at'):cell.pop(key,None)
                bases.append(cell)
            # Keep running trial records, bring each new base into its paired
            # task/seed group, and retain the previous arm order.
            cells=[]
            for c in m['cells']:
                cells.append(c)
                if c['arm']=='guide':
                    cells.append(next(b for b in bases if (b['host'],b['task'],b['seed'])==(c['host'],c['task'],c['seed'])))
            m.update(cells=cells,arms=list(ARMS),total_trials=len(cells),base_added_at=datetime.now(timezone.utc).isoformat())
            save(m)
        return m
    original = json.loads((ROOT/'artifacts/research_action_boundary_v2_launch_20261011.json').read_text())
    cells = []
    for hi, host in enumerate(HOSTS):
        for rep in range(2):
            seed = 2026102000 + hi*100 + rep
            for ti, task in enumerate(TASKS):
                rotation = (hi+rep+ti) % len(ARMS)
                for arm in ARMS[rotation:]+ARMS[:rotation]:
                    template = next(c for c in original['cells'] if c['task']==task and c['arm']==('guide' if arm=='base' else arm))
                    cfg = json.loads(Path(template['config']).read_text())
                    name = f'research-v2x-{arm}-{task}-seed{seed}-remote{host}-20261011'
                    cfg['job_name'] = name
                    actor = cfg['agents'][0]; actor['concurrency_group'] = name
                    actor['name']=arm
                    actor['kwargs'].update(api_base=f'http://109.22.128.{host}:18600/v1', sampling_seed=seed)
                    if arm=='base':actor['kwargs']['experience_use_guide']=False
                    JobConfig.model_validate(cfg)
                    path = ROOT/'artifacts'/f'{name}.json'
                    path.write_text(json.dumps(cfg, indent=2)+'\n')
                    cells.append(dict(host=host, task=task, arm=arm, seed=seed,
                        agent_timeout_sec=template['agent_timeout_sec'], config=str(path),
                        job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'),
                        status='prepared', pid=None, model_name=None))
    m = dict(created_at=datetime.now(timezone.utc).isoformat(), status='prepared',
        source_snapshot=str(SOURCE), cells=cells, total_trials=len(cells),
        tasks=TASKS, arms=ARMS, seeds_per_host=2, concurrency_per_host=4,
        hosts={str(h):dict(status='waiting_for_service', required_family='Qwen3.5' if h==161 else 'Qwen3.6') for h in HOSTS},
        official_agent_timeouts=True, primary_reply_cap=80000, returned_output_cap=131072,
        online_hidden_reward_used=False, public_evaluation_used_for_fitting=False,
        interpretation='Repeated development tasks; compare within model/host/task/seed. '
            'Same maximum budgets, account for actual compute. No held-out gain claim.',
        authorization='User added 153,148,157 for parallel tasks and Qwen3.5 on 161 when ready.')
    save(m); return m


def service(host):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def get(path):
        with opener.open(f'http://109.22.128.{host}:18600{path}', timeout=5) as response:
            return json.load(response)
    models=get('/v1/models')['data']; info=get('/get_model_info')
    model=models[0]['id']
    if not any(family in model for family in ('Qwen3.5','Qwen3.6')):
        raise ValueError(f'Expected Qwen3.5 or Qwen3.6; service advertises {model}')
    directory=Path(info['model_path'])
    if not (directory/'tokenizer.json').exists():
        directory=Path('/cpfs01/models/Qwen')/directory.name
    if not (directory/'tokenizer.json').exists():
        raise FileNotFoundError(f'Tokenizer unavailable for {model}')
    return 'openai/'+model.removeprefix('openai/'), str(directory)


async def ready(m, host):
    row=m['hosts'][str(host)]
    if row['status']=='ready':
        try:
            model,_=service(host)
            if model==row.get('model_name'):
                return True
        except Exception as error:
            row.update(status='waiting_for_service_or_preflight',last_error=f'{type(error).__name__}: {error}',
                last_checked_at=datetime.now(timezone.utc).isoformat())
            save(m);return False
    # Service discovery and full native generation/scoring/accounting probe.
    # Unready hosts remain queued; no existing inference service is modified.
    try:
        model, tokenizer = service(host)
        result=await asyncio.wait_for(probe(host, model, tokenizer,
            actor_class=SafeActionBoundaryValueMH), timeout=180)
        row.update(status='ready',model_name=model,tokenizer_path=tokenizer,
                   preflight=result,ready_at=datetime.now(timezone.utc).isoformat())
        for cell in m['cells']:
            if cell['host']!=host or cell['status'] not in ('prepared','reused_existing_base'):continue
            cfg=json.loads(Path(cell['config']).read_text())
            actor=cfg['agents'][0];actor['model_name']=model
            actor['kwargs']['llm_kwargs']['tokenizer_path']=tokenizer
            JobConfig.model_validate(cfg)
            Path(cell['config']).write_text(json.dumps(cfg,indent=2)+'\n')
            previous=cell.get('model_name')
            if previous and previous!=model:
                cell.setdefault('model_service_replacements',[]).append(previous)
            cell['model_name']=model
        print(json.dumps(dict(event='native_ready',host=host,model_name=model)),flush=True)
    except Exception as error:
        row.update(status='waiting_for_service_or_preflight',last_error=f'{type(error).__name__}: {error}',
                   last_checked_at=datetime.now(timezone.utc).isoformat())
    save(m);return row['status']=='ready'


def repair_inference_connection(cell):
    if cell['status']!='trial_error' or cell.get('previous_infrastructure_attempts'):return False
    exception=cell['result']['exception'] or {}
    if (exception.get('exception_type')!='RuntimeError' or
        exception.get('exception_message')!='SGLang /generate failed after three attempts' or
        'ConnectError' not in exception.get('exception_traceback','')):return False
    previous={k:cell[k] for k in ('job','config','log','pid','result')}
    cell['previous_infrastructure_attempts']=[previous]
    cfg=json.loads(Path(cell['config']).read_text());name=cfg['job_name']+'-connection-refill1'
    cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
    JobConfig.model_validate(cfg)
    path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
    cell.update(job=str(ROOT/'jobs'/name),config=str(path),log=str(ROOT/'logs'/f'{name}.log'),
        status='prepared',pid=None,infrastructure_refill_reason='Verified terminal ConnectError after inference service stopped')
    cell.pop('result',None);return True


async def schedule():
    m=prepare();m.update(scheduler_pid=os.getpid(),status='waiting_or_running');save(m)
    while True:
        collect(m)
        for cell in m['cells']:
            if not alive(cell.get('pid')) and repair_inference_connection(cell):
                save(m);print(json.dumps(dict(event='inference_connection_refill_queued',host=cell['host'],task=cell['task'],arm=cell['arm'])),flush=True)
        inventory=ROOT/'artifacts/reusable_base_inventory_20261011.json'
        if inventory.exists():
            references=json.loads(inventory.read_text())['selected_references']+m.get('registered_historical_base_references',[])
            first_seed={h:min(c['seed'] for c in m['cells'] if c['host']==h) for h in HOSTS}
            for cell in m['cells']:
                if cell['arm']!='base' or cell['status']!='reused_existing_base':continue
                reference=next((r for r in references if r['model']==cell['model_name'] and r['task']==cell['task']),None)
                if reference:
                    cell.update(reused_baseline_result=reference['result']['result'],
                        reused_baseline_config=reference['config'],reuse_selection_pending=False,
                        reuse_is_strict_model_host_seed_budget_match=False)
                elif cell['seed']==first_seed[cell['host']]:
                    # One new control only where no existing model/task base
                    # was found. Do not repeat it for every research seed.
                    cell.update(status='prepared',reuse_selection_pending=False,
                        missing_base_reason='No completed existing base for this model and task')
                else:
                    cell.update(reuse_selection_pending=False,
                        reuse_policy='Use first-seed new control descriptively when it completes')
        await asyncio.gather(*(ready(m,h) for h in HOSTS))
        for host in HOSTS:
            if m['hosts'][str(host)]['status']!='ready':continue
            host_limit=m.get('concurrency_by_host',{}).get(str(host),m['concurrency_per_host'])
            occupied=sum(c['host']==host and alive(c.get('pid')) for c in m['cells'])
            for cell in pending_order(m):
                if occupied>=host_limit:break
                if cell['host']!=host or cell['status']!='prepared':continue
                with Path(cell['log']).open('ab') as out:
                    p=subprocess.Popen(['bash',str(RUNNER),'--config-plan',cell['config'],'--run'],
                        cwd=ROOT,env=dict(os.environ,V78_SOURCE_SNAPSHOT=cell.get('source_snapshot',str(SOURCE))),
                        stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                cell.update(pid=p.pid,status='running',launched_at=datetime.now(timezone.utc).isoformat(),
                    launched_host_concurrency_limit=host_limit)
                if cell.get('linked_manifest'):
                    linked_path=Path(cell['linked_manifest']);linked=json.loads(linked_path.read_text())
                    for worker in linked['cells']:
                        if worker['job']==cell['job']:
                            worker.update(pid=p.pid,status='running',launched_at=cell['launched_at'])
                    linked_path.write_text(json.dumps(linked,indent=2)+'\n')
                occupied+=1;save(m)
                print(json.dumps(dict(event='launched',host=host,task=cell['task'],arm=cell['arm'],seed=cell['seed'],pid=p.pid)),flush=True)
        save(m)
        if all(c['status'] in ('finished','trial_error','stopped_without_result','reused_existing_base') for c in m['cells']):
            m['status']='finished';save(m);return
        await asyncio.sleep(15)


if __name__=='__main__':
    import sys
    if '--schedule' in sys.argv:
        asyncio.run(schedule())
    else:
        m=prepare()
        if not alive(m.get('scheduler_pid'), MARKER):
            with (ROOT/'logs/research_expanded_boundary_scheduler_20261011.log').open('ab') as out:
                p=subprocess.Popen(['bash',str(ROOT/'scripts/run_research_expanded_boundary.sh')],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            m.update(scheduler_pid=p.pid,status='starting');save(m)
        print(json.dumps(dict(manifest=str(MANIFEST),trials=m['total_trials'],scheduler_pid=m['scheduler_pid'])))
