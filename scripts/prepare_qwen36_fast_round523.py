"""Move only queued/invalid Skills work into parallel missing-only shards."""
import copy,json,os,shutil,sys,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));A=R/'artifacts';D=A/'qwen36_fast_completion_round523_20261105';B=A/'exploration_window_round509_20261103/jobs'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
 if (D/'registration.json').exists():print('Already registered');return
 sources=[B/f'qwen36_skillsbench_coupled_recovery_{ph}_s111' for ph in ('pilot','confirmation','remaining')]
 sources.append(A/'qwen36_legacy_skills_round522_20261105/jobs/qwen36_skillsbench_persistent_r3_confirmation_s111')
 jobs=[];origins=[]
 from scripts.finish_qwen35_matched_skills_round514 import transfer_idle_workers
 for source in sources:
  flag=source/'stop_new_tasks_round433.json'
  if flag.exists() and read(flag).get('repair_round')!=523:continue
  flag.write_text(json.dumps(dict(repair_round=523,at=time.time(),reason='Preserve in-flight trials; run queued/infrastructure cases in parallel shards')))
  original=read(source/'job.json');manifest=read(source/'manifest.json');rows=manifest.get('rows',[])
  pending=[r for r in rows if not r.get('valid') and r.get('phase') not in ('running','resource_blocked')]
  origins.append(dict(folder=str(source),valid_before=sum(bool(r.get('valid')) for r in rows),running_kept=[r['task'] for r in rows if not r.get('valid') and r['phase']=='running'],offloaded=[r['task'] for r in pending]))
  for index in range(0,len(pending),8):
   selected=pending[index:index+8];f=D/'jobs'/(source.name+'_fast'+str(index//8));f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(original)
   j.update(id=f.name,folder=str(f),tasks=[r['task'] for r in selected],concurrency=min(8,len(selected)),environment_preparation_limit=min(4,len(selected)),prior_sources=[str(source)],reused={},fast_origin523=str(source))
   # Keep the exact original seed-task map and model slot directory.
   assert j['seed_tasks']==original['seed_tasks'] and j['slot_directory']==original['slot_directory']
   (f/'job.json').write_text(json.dumps(j,indent=2));m=copy.deepcopy(manifest);m.update(run=str(f),rows=copy.deepcopy(selected),concurrency_per_arm=j['concurrency'])
   for row in m['rows']:row.update(phase='queued',error=None,attempt_limit=len(row.get('attempts',[]))+2)
   for name in ('runtime','runtime.tar.gz','tasks.tar.gz','tasks_repair_round320.tar.gz','official_agent_runtime_round320.tar.gz','environment_overrides_round320'):
    p=f/name
    if not p.exists():p.symlink_to((source/name).resolve())
   (f/'private').mkdir(exist_ok=True);p=f/'private/network_proxy_round315.json';shutil.copyfile(source/'private/network_proxy_round315.json',p);p.chmod(0o600)
   (f/'manifest.json').write_text(json.dumps(m,indent=2));(f/'manifest_before_retry_round315.json').write_text(json.dumps(m,indent=2));(f/'retry_controller_round315.json').write_text(json.dumps(dict(workers={})))
   # Resume the original request ordinal after infrastructure attempts.
   for name in ('physical_calls.jsonl','research_replies.jsonl'):
    p=source/name
    if p.exists():
     with (f/name).open('w') as out:
      for line in p.open():
       if line.endswith('\n') and json.loads(line).get('scenario') in j['tasks']:out.write(line)
   # This helper only transfers finished, unowned/prepared workers. Initialize
   # the new manifest first, so use a temporary origin-only staging folder.
   staging=f/'worker_transfer523';staging.mkdir(exist_ok=True)
   count=transfer_idle_workers(staging,j['concurrency'])
   origin=staging/'fresh_worker_origin'
   if origin.exists():
    destination=f/'fresh_worker_origin'
    if not destination.exists():shutil.move(str(origin),str(destination))
    # Correct the destination recorded in the shared VM ownership pool.
    from power_agent.skills_vm_pool_round376 import locked
    with locked() as pool:
     for record in read(destination/'retry_controller_round315.json').get('workers',{}).values():
      sid=record.get('session_id')
      if sid and pool['sessions'].get(sid,{}).get('owner')==str(staging):pool['sessions'][sid]['owner']=str(f)
    prepared=read(destination/'retry_controller_round315.json').get('workers',{})
    for name in prepared:
     config=destination/'private'/(name+'.json')
     if config.exists():
      target=f/'private'/(name+'.json');shutil.copyfile(config,target);target.chmod(0o600)
    (f/'retry_controller_round315.json').write_text(json.dumps(dict(workers=prepared)))
   jobs.append(dict(id=j['id'],tag='qwen36',benchmark='skillsbench',folder=str(f),spec=str(f/'job.json'),planned=len(j['tasks']),runner='run_experiment_job_round509.py',origin=str(source),reused_workers=count))
 reg=dict(at=time.time(),jobs=jobs,origins=origins,protocol='User requests urgent Qwen3.6 completion. Original controllers drain in-flight tasks only. Shards contain only queued or invalid infrastructure rows, never valid outcomes or live task attempts. Preserve exact sampler, seed, canonical task indices, task budgets, shared12 physical request slots, and prior request ordinals. Prepare up to4 environments per shard; reuse finished VM workers. Merge only first valid outcomes including zero under the original coordinator lock. Main and legacy configurations remain separate. Automation continues unchanged.')
 (D/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps(dict(shards=len(jobs),offloaded=sum(j['planned'] for j in jobs),reused_workers=sum(j['reused_workers'] for j in jobs),running_trials_preserved=sum(len(o['running_kept']) for o in origins))))
if __name__=='__main__':main()
