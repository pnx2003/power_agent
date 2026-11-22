"""Independent readback: 16tasks x2 strata, zero actor/model/environment calls."""
import json,os,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT));sys.path.insert(1,'/cpfs01/pnx/terminal-bench-2-1')
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
from scripts import paired_external_collection_support as s
from harbor.models.task.task import Task
OUT=ROOT/'artifacts/tmax_e67d_original_verifier_compatibility_20261011'
namespace=dict(vars(s))
exec((OUT/'external_configuration_before_compatibility_review.py').read_text(),namespace)
before=namespace['external_configuration'];flags={'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','PYTEST_ADDOPTS':'--assert=plain'}
rows=json.loads(s.INITIAL_HEAD_PROTOCOL.read_text())['rows'];checks=[]
for protocol in [s.INITIAL_HEAD_PROTOCOL,s.LOW_RESOURCE_INITIAL_HEAD_PROTOCOL]:
 for row in rows:
  task=Task(Path(row['task_path']))
  args=SimpleNamespace(model='diagnostic-no-model-calls',api_base='http://diagnostic.invalid/v1',seed=101,compiled_guide=str(ROOT/'data/tmax_cohort16_guide_compile_20261011/compiled_experiences.json'),capture_batches=0,head_barrier=True,tokenizer='/tmp/diagnostic-no-tokenizer-load',protocol=protocol,native_image_cache=str(ROOT/'artifacts/tmax_native_training_image_cache_training5_20261011'),name='diagnostic-config-readback')
  old=before(args,task);new=s.external_configuration(args,task)
  expected=json.loads(json.dumps(old))
  if task.paths.task_dir.name=='task_000001_e67d5628':expected['verifier']['env']={**(expected['verifier'].get('env') or {}),**flags}
  equal=new==expected
  checks.append(dict(task=task.paths.task_dir.name,resource_protocol=str(protocol),only_authorized_e67d_verifier_env_difference=equal,actor_configuration_unchanged=old['agent']==new['agent'],environment_configuration_unchanged=old['environment']==new['environment'],other_verifier_fields_unchanged={k:v for k,v in old['verifier'].items() if k!='env'}=={k:v for k,v in new['verifier'].items() if k!='env'}))
primary=Path('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages/harbor/trial/trial.py').read_text()
secondary=(ROOT/'scripts/run_paired_external_guide_collection.py').read_text()
report=dict(model_calls=0,actor_calls=0,environment_calls=0,configuration_cases=len(checks),passed=all(r['only_authorized_e67d_verifier_env_difference'] for r in checks),primary_verifier_consumes_config_env='override_env=self.config.verifier.env or None' in primary,secondary_verifier_consumes_same_config_env='override_env=trial.config.verifier.env or None' in secondary,old_results_modified=False,checks=checks)
(OUT/'future_configuration_independent_review.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='checks'}));raise SystemExit(0 if report['passed'] else 1)
