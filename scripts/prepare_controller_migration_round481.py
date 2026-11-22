"""Resume on the surviving coordinator; retain every valid outcome."""
import copy,json,shutil
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts/experiment_completion_round480_20261101';NEW=ROOT/'artifacts/controller_migration_round481_20261102';NEW.mkdir(parents=True,exist_ok=True)
reg=json.loads((R/'skills_resume_registration.json').read_text());out=[]
for index,j in enumerate(reg['jobs']):
 old=Path(j['folder']);campaign=NEW/'skills'/j['policy'];campaign.mkdir(parents=True,exist_ok=True)
 for p in Path(j['campaign']).iterdir():
  if p.name in ['jobs','progress.json']:continue
  dest=campaign/p.name
  if not dest.exists():dest.symlink_to(p.resolve(),target_is_directory=p.is_dir())
 folder=campaign/'jobs'/old.name;folder.mkdir(parents=True,exist_ok=True);manifest=json.loads((old/'manifest.json').read_text());manifest['run']=str(folder)
 for row in manifest['rows']:
  if not row.get('valid'):
   row['prior_attempts']=row.get('prior_attempts',[])+row.get('attempts',[]);row.update(attempts=[],phase='queued',worker=None,error=None,attempt_limit=3)
 (folder/'manifest.json').write_text(json.dumps(manifest,indent=2));shutil.copyfile(old/'progress.json',folder/'progress.json');(folder/'private').mkdir(exist_ok=True)
 shutil.copyfile(old/'private/network_proxy_round315.json',folder/'private/network_proxy_round315.json');(folder/'private/network_proxy_round315.json').chmod(0o600)
 for n in ['runtime','runtime.tar.gz','tasks.tar.gz','tasks_repair_round320.tar.gz','official_agent_runtime_round320.tar.gz','environment_overrides_round320']:
  if not (folder/n).exists():(folder/n).symlink_to((old/n).resolve(),target_is_directory=(old/n).is_dir())
 (folder/'retry_controller_round315.json').write_text(json.dumps(dict(workers={})))
 j.update(campaign=str(campaign),folder=str(folder),port=38600+index,resumed_from=str(old),host='141',node='141');j['spec']=str(folder/'spec.json');(folder/'spec.json').write_text(json.dumps(j,indent=2));out.append(dict(id=j['id'],folder=str(folder),spec=j['spec'],script='run_skills_mainline_scale_round461.py',pending=sum(not x.get('valid') for x in manifest['rows'])))
(R/'skills_resume_registration_before481.json').write_text((R/'skills_resume_registration.json').read_text());(R/'skills_resume_registration.json').write_text(json.dumps(reg,indent=2))
for tag,policy in [('glm','fixed_base_s111_native'),('glm','auto_typed_balanced_p2468_s111'),('qwen36','fixed_base_s111_native'),('qwen36','auto_typed_balanced_p2468_s111')]:
 folder=R/'jobs'/f'{tag}_automationbench_{policy}';out.append(dict(id=folder.name,folder=str(folder),spec=str(folder/'job.json'),script='run_completion_job_round480.py'))
(NEW/'registration.json').write_text(json.dumps(dict(jobs=out),indent=2));print([(j['id'],j.get('pending')) for j in out])
