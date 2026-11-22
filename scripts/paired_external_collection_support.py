"""External collector setup and readiness gates; no model calls on import."""
import importlib.util,json,os,re,sys
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
FROZEN=ROOT/'artifacts/research_action_boundary_v2_source_20261011'
sys.path.insert(0,str(FROZEN));sys.path.insert(1,str(ROOT));sys.path.insert(2,'/cpfs01/pnx/terminal-bench-2-1')
spec=importlib.util.spec_from_file_location('paired_guide_collection',ROOT/'power_agent/paired_guide_collection.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
head_spec=importlib.util.spec_from_file_location('paired_head_barrier_collection',ROOT/'power_agent/paired_head_barrier_collection.py')
head_module=importlib.util.module_from_spec(head_spec);sys.modules[head_spec.name]=head_module;head_spec.loader.exec_module(head_module)
from scripts.probe_tmax_training_environment import PublicDockerfileAgentBayEnvironment
from scripts.cache_tmax_native_training_images import import_native_image
from harbor.models.task.task import Task

TEMPLATE=ROOT/'artifacts/research-v8b-guide-vulnerable-secret-seed2026108800-remote148-20261011.json'
PROTOCOL=ROOT/'artifacts/paired_training_cohort16_protocol_20261011.json'
HEAD_PROTOCOL=ROOT/'artifacts/paired_training_cohort16_head_barrier_protocol_20261011.json'
INITIAL_HEAD_PROTOCOL=ROOT/'artifacts/paired_training_cohort16_initial_head_barrier_protocol_20261011.json'
LOW_RESOURCE_INITIAL_HEAD_PROTOCOL=ROOT/'artifacts/paired_training_cohort16_initial_head_barrier_L8192_protocol_20261012.json'
E67D_VERIFIER_COMPATIBILITY_REPORT=ROOT/'artifacts/tmax_e67d_original_verifier_compatibility_20261011/report.json'
E67D_VERIFIER_ENV={'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','PYTEST_ADDOPTS':'--assert=plain'}

def e67d_verifier_compatibility(task_name):
    """Future verifier-only compatibility, justified by the actual native probe."""
    if task_name!='task_000001_e67d5628':return None
    proof=json.loads(E67D_VERIFIER_COMPATIBILITY_REPORT.read_text())
    successful=[a for a in proof['attempts'] if a.get('completed_test_execution') is True]
    counts=proof['native_test_execution_counts']
    if not (proof.get('task')==task_name and proof.get('phase')=='native_diagnostic_completed'
        and proof.get('cleanup_complete') is True and proof.get('original_public_test_script_byte_equal') is True
        and proof.get('native_dependency_stack_unchanged') is True and proof.get('package_upgrade') is False
        and proof.get('build_report',{}).get('native_import_validated') is True
        and len(successful)==1 and successful[0].get('name')=='no_autoload_plain'
        and successful[0].get('verifier_only_environment')==E67D_VERIFIER_ENV
        and counts.get('collected')==5 and counts.get('executed')==5
        and counts.get('collection_or_fixture_errors')==0):
        raise RuntimeError('e67d verifier compatibility requires the completed unchanged-source native execution proof')
    return dict(report=str(E67D_VERIFIER_COMPATIBILITY_REPORT),env=dict(E67D_VERIFIER_ENV),
        scope='Future verifier process only; original tests/packages unchanged; old invalid scores and costs retained')

def cache_record(task,cache):
    path=Path(cache)/(task.paths.task_dir.name+'.json')
    row=json.loads(path.read_text())
    if row.get('phase')!='ready' or not all(row.get(k) is True for k in ('native_task_canary_passed','fixtures_present','task_environment_ready')):
        raise RuntimeError('Original task image must pass fixtures/packages/tmux/resource native canaries before use')
    if row.get('declared_public_python_dependencies_complete') is False:
        raise RuntimeError('Original public environment dependencies are incomplete')
    archive=Path(row['archive'])
    if not archive.exists() or archive.stat().st_size!=row['archive_bytes']:
        raise RuntimeError('Expected exact built-image archive is unavailable')
    return path,row

class CachedOnlyExternalEnvironment(PublicDockerfileAgentBayEnvironment):
    """A collector never silently rebuilds an unpinned original image."""
    async def _pull_image(self,image):
        path=self.native_image_cache/(self.environment_dir.parent.name+'.json')
        record=json.loads(path.read_text())
        if not all(record.get(k) is True for k in ('native_task_canary_passed','fixtures_present','task_environment_ready')):
            raise RuntimeError('Cached task environment has not passed native canaries')
        imported=await import_native_image(self,image,record)
        self.build_report=dict(phase='loaded_exact_original_native_archive',cache_record=str(path),**imported)

def task_and_split(task_root,task_name,split,fit_allowed,protocol=PROTOCOL):
    task=Task(Path(task_root)/task_name)
    rows=json.loads(Path(protocol).read_text())['rows']
    row=next((r for r in rows if r['task']==task_name),None)
    if row is None or row['split']!=split or row['fit_allowed']!=fit_allowed:
        raise ValueError('Task and declared fit permission must match the pre-label task-group protocol')
    original=Task(Path(row['task_path']))
    if task.instruction!=original.instruction:
        raise ValueError('Supplied task root differs from the predeclared public instruction')
    # Compare public environment bytes only; hidden tests/solutions are unopened.
    def source(directory):
        return {str(p.relative_to(directory)):p.read_bytes() for p in directory.rglob('*') if p.is_file()}
    if source(task.paths.environment_dir)!=source(original.paths.environment_dir):
        raise ValueError('Supplied original public environment differs from the protocol source')
    return task,row

def external_configuration(args,task):
    config=json.loads(TEMPLATE.read_text())
    agent=config['agents'][0]
    agent['import_path']='paired_guide_collection:PairedGuideCollector'
    if getattr(args,'head_barrier',False):
        agent['import_path']='paired_head_barrier_collection:PairedHeadBarrierCollector'
        agent['kwargs']['head_barrier_enabled']=True
    agent['model_name']=args.model
    kwargs=agent['kwargs']
    kwargs.update(api_base=args.api_base,sampling_seed=args.seed,
        sampling_budget_sec=task.config.agent.timeout_sec,
        experience_index_path=str(Path(args.compiled_guide).resolve()),
        collection_capture_batches=args.capture_batches,
        collection_inherit_host_resources=True)
    kwargs['llm_kwargs']['tokenizer_path']=str(Path(args.tokenizer).resolve())
    low_resource=Path(args.protocol).resolve()==LOW_RESOURCE_INITIAL_HEAD_PROTOCOL.resolve()
    trials_dir=ROOT/'artifacts/paired_external_collection_20261011'
    if low_resource:
        protocol=json.loads(LOW_RESOURCE_INITIAL_HEAD_PROTOCOL.read_text())
        expected=dict(total_token_limit=8192,max_reply_tokens=80000,block_size=4096,initial_head_cap=4096,task_agent_seconds=600,
            sampling_boundary_reserve_seconds=90,meaningful_action_limit=128,max_episodes=1000000,repeated_action_limit=8,scorer_returned_tokens=0)
        if protocol['collection_resource_profile']!=expected or args.capture_batches!=0 or not args.head_barrier:
            raise RuntimeError('Frozen L8192 stratum contract mismatch')
        if task.config.agent.timeout_sec!=600 or kwargs['llm_kwargs']['max_tokens']!=80000 or kwargs['block_size']!=4096 or kwargs['meaningful_action_limit']!=128 or kwargs['repeated_action_limit']!=8 or kwargs['sampling_boundary_reserve_sec']!=90:
            raise RuntimeError('L8192 must preserve original guide/time/controller contract')
        kwargs['total_token_limit']=8192
        trials_dir=ROOT/'artifacts/paired_external_collection_L8192_20261012'
        if Path(protocol['trial_namespace']).resolve()!=trials_dir.resolve():raise RuntimeError('Frozen low-resource trial namespace differs')
    environment=config['environment']
    environment['import_path']='scripts.paired_external_collection_support:CachedOnlyExternalEnvironment'
    environment['kwargs'].pop('hf_endpoint',None)
    environment['kwargs'].update(native_image_cache=str(Path(args.native_image_cache).resolve()),score_before_artifact_collection=True)
    compatibility=e67d_verifier_compatibility(task.paths.task_dir.name)
    if compatibility:
        config['verifier'].setdefault('env',{}).update(compatibility['env'])
    return dict(task=dict(path=str(task.paths.task_dir)),trial_name=args.name,
        trials_dir=str(trials_dir),
        agent=agent,environment=environment,verifier=config['verifier'],
        timeout_multiplier=1.0,environment_build_timeout_multiplier=10.0)

def resource_canary(task,cache,report,capture_batches=4):
    data=json.loads(Path(report).read_text())
    if not data.get('passed') or not data.get('cleanup_complete') or not data.get('native_import_validated'):
        raise RuntimeError('External filesystem/shell fork, exact import and actual resource canary must pass and clean up')
    if data.get('task')!=task.paths.task_dir.name or Path(data['cache_record']).resolve()!=Path(cache).resolve():
        raise RuntimeError('Resource canary must use the same task and exact cache record')
    if data.get('collection_capture_batches',4)!=capture_batches:
        raise RuntimeError('Native canary must cover the declared initial or completed-batch fork boundary')
    return data

def _task_2a1_missing_readiness_signal(base,content,pytest_counts):
    """Narrow ordinary actor-output failure; NOT a generic setup-error waiver."""
    base=Path(base);root=base.parent if base.name=='secondary' else base
    config_path=root/'config.json'
    if not config_path.exists():return None
    task_path=Path(json.loads(config_path.read_text()).get('task',{}).get('path',''))
    if task_path.name!='task_000003_2a1af405':return None
    instruction=task_path/'instruction.md'
    required='Once the service is successfully running on port 8080, write a file at `/home/user/service_ready.txt` containing the word "READY"'
    if not instruction.exists()or required not in instruction.read_text():return None
    expected={'test_unauthorized_no_token','test_unauthorized_wrong_token',
              'test_valid_request_schema_and_data','test_valid_request_page_2'}
    names=re.findall(r'ERROR at setup of\s+(\w+)',content)
    assertion='Service ready signal file (/home/user/service_ready.txt) not found.'
    assertions=[line.strip()for line in content.splitlines()if re.match(r'^E\s+AssertionError:',line)]
    error_lines=[line.strip()for line in content.splitlines()if re.match(r'^E\s+',line)]
    reward=base/'verifier/reward.txt'
    if not (len(names)==4 and set(names)==expected and len(assertions)==4
        and all(line=='E       AssertionError: '+assertion for line in assertions)
        and all(assertion in line or re.match(r'^E\s+(?:assert False|\+\s+where False = wait_for_service\(\))$',line) for line in error_lines)
        and re.search(r'\bcollected 4 items\b',content)
        and pytest_counts=={'errors':4} and reward.exists()and reward.read_text().strip()=='0'):
        return None
    return dict(task=task_path.name,public_instruction=str(instruction),
        actor_required_output='/home/user/service_ready.txt',collected_tests=4,
        completed_task_readiness_setup_assertions=4,test_bodies_executed=0,
        ordinary_model_reward=0,classification='Task-specific missing required actor readiness signal, not evaluator infrastructure failure',
        evidence='Original completed stdout has exactly four declared fixture assertions and raw reward0; no new grading or actor call')

def official_verifier_evidence(directory):
    """Screen actual completed official outputs, retaining ordinary model failures.

No CTRF requirement: pytest, unittest and explicit standalone run summaries
can attest execution. This screens detected evaluator faults, not universal
correctness of the original verifier or independence of its tests.
"""
    base=Path(directory);directory=base/'verifier';path=directory/'test-stdout.txt'
    if not path.exists():return dict(valid=False,reason='missing_original_official_stdout',stdout=str(path))
    content=path.read_text(errors='replace')
    faults=[]
    if re.search(r'ERROR:\s*(?:file or directory not found|not found:)|no tests ran|collected 0 items',content,re.I):
        faults.append('official_test_path_missing_or_zero_tests')
    if re.search(r'ERROR collecting|Interrupted:.*error.*collection|ImportError while importing test module',content,re.I):
        faults.append('official_test_collection_or_import_error')
    # This known official-runtime fault also appears in completed pytest failure
    # summaries. Ordinary absent actor files/AssertionError are valid failures.
    unbound='UnboundLocalError' in content
    official_origin=bool(re.search(r'(?:/tests/|/verifier/|\btest_)[^\n]*:\d+:\s*UnboundLocalError',content))
    actor_origin=bool(re.search(r'File [\"\'](?:/app/|/home/user/|/root/)[^\"\']+[\"\'], line',content))
    if unbound and (official_origin or not actor_origin):faults.append('detected_original_verifier_UnboundLocalError')
    pytest_counts={}
    for line in content.splitlines():
        if re.search(r'\bin\s+[\d.]+(?:s| seconds?)\b',line):
            counts={name:int(number) for number,name in re.findall(r'(\d+)\s+(passed|failed|skipped|errors?|xfailed|xpassed)\b',line)}
            if counts:pytest_counts=counts
    executed=pytest_counts.get('passed',0)+pytest_counts.get('failed',0)
    unittest=re.search(r'Ran\s+(\d+)\s+tests?\s+in\s+[\d.]+s',content)
    if unittest and re.search(r'^\s*(?:OK|FAILED\s*\()',content,re.M):executed=max(executed,int(unittest.group(1)))
    standalone=re.search(r'(?:Tests run|Total tests|Executed tests):\s*(\d+)',content,re.I)
    if standalone and re.search(r'(?:passed|failed|success|failure|completed)',content,re.I):executed=max(executed,int(standalone.group(1)))
    ctrf=directory/'ctrf.json';ct_summary=None
    if ctrf.exists():
        ct_summary=json.loads(ctrf.read_text()).get('results',{}).get('summary',{})
        ct_executed=sum(ct_summary.get(k,0) or 0 for k in ('passed','failed'))
        executed=max(executed,ct_executed)
    task_assertions=_task_2a1_missing_readiness_signal(base,content,pytest_counts)
    if executed<=0 and task_assertions is None:faults.append('no_completed_official_test_execution_evidence')
    if pytest_counts.get('error',0)+pytest_counts.get('errors',0)>0 and executed<=0 and task_assertions is None:
        faults.append('official_setup_error_without_executed_test')
    return dict(valid=not faults,stdout=str(path),completed_tests=executed,
        pytest_summary=pytest_counts,optional_ctrf_summary=ct_summary,
        ordinary_task_setup_assertion_evidence=task_assertions,
        detected_faults=faults,scope='Actual original verifier completion evidence; ordinary model-output assertions remain valid failures; no universal verifier-correctness claim')

def head_pair_validity(collection,directory,canary):
    """Per-pair gates distinct from predeclared task-group fit permission."""
    from scripts.audit_paired_guide_collection import native_prefix
    records=collection.get('head_records',{})
    heads=[records.get(str(i)) for i in (0,1)]
    contexts=[native_prefix(h['response']) if h else None for h in heads]
    prefix=collection.get('public_prefix_path');suffix=collection.get('secondary_public_history')
    histories_equal=False
    if prefix and suffix and Path(prefix).exists() and Path(suffix).exists():
        public=json.loads(Path(prefix).read_text())['turns']
        continuation=json.loads(Path(suffix).read_text())
        histories_equal=continuation[:len(public)]==public
    labels=[(collection.get(k) or {}).get('rewards',{}).get('reward') for k in ('primary_verifier_result','secondary_verifier_result')]
    official={name:official_verifier_evidence(base) for name,base in (('primary',Path(directory)),('secondary',Path(directory)/'secondary'))}
    resource_states=collection.get('branch_resource_states',[])
    b=collection.get('common_remaining_tokens')
    profiles=[collection.get(k) for k in ('primary_resources','secondary_resources')]
    checks=dict(head_barrier_committed=collection.get('head_barrier_status')=='committed',
        complete_head_context_verified=all(c is not None for c in contexts) and contexts[0]==contexts[1],
        full_prefix_history_verified=histories_equal,
        actual_resources_verified=canary.get('passed') is True and profiles[0] is not None and profiles[0]==profiles[1]==canary['original_resources'],
        common_tail_resource_verified=len(resource_states)==2 and isinstance(b,int) and b>=0 and all(s['limit']-s['used']==b for s in resource_states),
        both_actors_stopped=collection.get('both_actors_done') is True,
        original_official_labels_valid=all(isinstance(x,(int,float)) and not isinstance(x,bool) and x in (0,1) for x in labels),
        original_official_execution_verified=all(v['valid'] for v in official.values()),
        verifier_after_both_stops=collection.get('verifier_start_after_both_actor_stop') is True and collection.get('first_verifier_start_monotonic',-1)>=max(collection.get('primary_sampler_stop_monotonic',float('inf')),collection.get('secondary_actor_stop_monotonic',float('inf'))))
    return dict(valid=all(checks.values()),checks=checks,labels=labels,official_execution=official,
        paired_outcome_T=labels[1]-labels[0] if checks['original_official_labels_valid'] else None,
        context_scope='Actual client request base-context IDs, not provider-internal state or full process-memory equivalence')
