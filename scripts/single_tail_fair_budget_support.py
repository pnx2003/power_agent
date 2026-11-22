"""Frozen same-slot single-tail setup; no actor, encoder or VM calls on import."""
import json
import re
from pathlib import Path

from scripts.probe_tmax_training_environment import PublicDockerfileAgentBayEnvironment
from scripts.cache_tmax_native_training_images import import_native_image

ROOT = Path('/cpfs01/pnx/power_agent')


class SingleTailCachedEnvironment(PublicDockerfileAgentBayEnvironment):
    async def _pull_image(self, image):
        path = self.native_image_cache / (self.environment_dir.parent.name + '.json')
        record = json.loads(path.read_text())
        if not all(record.get(k) is True for k in
                   ('native_task_canary_passed', 'fixtures_present', 'task_environment_ready')):
            raise RuntimeError('Original public task cache is not ready')
        imported = await import_native_image(self, image, record)
        self.build_report = dict(phase='loaded_exact_original_native_archive',
                                 cache_record=str(path), **imported)


def native_proof(manifest, configuration, launch=False):
    path = Path(manifest['required_native_canary'])
    proof = json.loads(path.read_text())
    checkpoint = Path(proof['source_checkpoint'])
    frozen = Path(manifest['source_snapshot'])
    source_equal = (checkpoint / 'prototype_round25_same_slot_single_tail.py').read_bytes() == (
        frozen / 'scripts/prototype_round25_same_slot_single_tail.py').read_bytes()
    policy_names = ('factorial_artifact_mcmc_power', 'artifact_mcmc_power',
                    'practical_experience_mh', 'diagnostic_experience_power')
    source_equal = source_equal and all((checkpoint / (name + '.py')).read_bytes() == (
        frozen / 'power_agent' / (name + '.py')).read_bytes() for name in policy_names)
    checks = dict(completed=proof.get('phase') == 'completed',
                  passed=proof.get('passed') is True,
                  cleanup=proof.get('cleanup_complete') is True,
                  exact_import=proof.get('native_import_validated') is True,
                  fixed_guide_constructor=proof.get('actual_constructor_public_instruction_membership_preflight') is True,
                  zero_model=proof.get('real_model_calls') == 0,
                  no_hidden=proof.get('hidden_official_tests_uploaded_or_run') is False,
                  source_equal=source_equal,
                  chosen_session=proof.get('chosen_session_identity_adopted') is True,
                  chosen_rng=proof.get('chosen_model_RNG_identity_adopted') is True,
                  published=proof.get('recorded_publication_complete') is True)
    if launch and not all(checks.values()):
        raise RuntimeError('Corrected native single-tail proof is not passed and cleaned: ' + str(checks))
    return dict(path=str(path), ready=all(checks.values()), checks=checks,
                scope='Generic same-slot native mechanics with synthetic heads on c19; own task cache/preparation checked separately; not actor or gain proof')


def validate_public_inputs(manifest, item):
    from harbor.models.task.task import Task
    from power_agent.reference_context import normalized
    config = json.loads(Path(item['configuration']).read_text())
    task = Task(Path(config['task']['path']))
    public = Path(item['public_task_input_snapshot'])
    for name in ('instruction.md', 'task.toml'):
        if (public / name).read_bytes() != (task.paths.task_dir / name).read_bytes():
            raise RuntimeError('Original public instruction/task settings changed after freeze')
    def content(directory):
        return {str(p.relative_to(directory)):p.read_bytes() for p in directory.rglob('*') if p.is_file()}
    if content(public / 'environment') != content(task.paths.environment_dir):
        raise RuntimeError('Original public environment changed after freeze')
    record = json.loads(Path(item['cache_record']).read_text())
    if record.get('phase') != 'ready' or not all(record.get(k) is True for k in
                   ('native_task_canary_passed', 'fixtures_present', 'task_environment_ready')):
        raise RuntimeError('Task native image readiness failed')
    archive = Path(record['archive'])
    if archive.stat().st_size != record['archive_bytes']:
        raise RuntimeError('Exact public image archive is incomplete')
    guide = json.loads(Path(manifest['frozen_guide']).read_text())
    matched = any(normalized(r.get('instruction', '')) == normalized(task.instruction)
                  for r in guide['records'])
    if not matched:
        raise RuntimeError('Original public instruction is absent from frozen guide')
    prep = json.loads(Path(item['source_preparation']).read_text())
    rows = list(prep.get('tasks', {}).values()) if isinstance(prep.get('tasks'), dict) else prep.get('tasks', [])
    prepared = next((r for r in rows if r.get('name', r.get('task')) == task.paths.task_dir.name), None)
    if not prepared or prepared.get('passed') is not True or prepared.get('cleanup_complete') is not True:
        raise RuntimeError('Original own-task native preparation must have passed and cleaned')
    return config, task, dict(cache_record=item['cache_record'], archive_bytes=record['archive_bytes'],
        original_instruction_in_frozen_guide=matched, source_preparation=item['source_preparation'],
        frozen_original_public_input_byte_equal=True,
        preparation_passed=True, preparation_cleaned=True,
        original_native_cpu_memory=dict(cpus=task.config.environment.cpus,
                                        memory_mb=task.config.environment.memory_mb))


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
