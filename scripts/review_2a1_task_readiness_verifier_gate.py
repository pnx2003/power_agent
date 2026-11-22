"""Task-specific existing R0 fixture assertion correction, no new scoring."""
import json
import tempfile
from datetime import datetime,timezone
from pathlib import Path
from scripts.paired_external_collection_support import ROOT,official_verifier_evidence,head_pair_validity


def main():
    task=ROOT/'data/tmax_executable_cohort16_tasks_20261011/task_000003_2a1af405'
    instruction=(task/'instruction.md').read_text();tests=(task/'tests/test_final_state.py').read_text()
    assert 'write a file at `/home/user/service_ready.txt` containing the word "READY"'in instruction
    assert "os.path.exists('/home/user/service_ready.txt')"in tests
    assertion='assert wait_for_service(), "Service ready signal file (/home/user/service_ready.txt) not found."'
    assert assertion in tests and '@pytest.fixture(autouse=True)'in tests
    rows=[];example=None
    for name in ['paired_external_collection_20261011','paired_external_collection_L8192_20261012']:
        for directory in sorted((ROOT/'artifacts'/name).glob('tmax-*-initial-head-*-training-pilot-20261011')):
            if '2a1af405'not in directory.name:continue
            path=directory/'collection.json'
            if not path.exists():continue
            c=json.loads(path.read_text())
            if not c.get('status','').startswith('completed_'):continue
            canary=json.loads(Path(c['resource_canary']).read_text())
            current=head_pair_validity(c,directory,canary)
            assert current['valid']and current['labels']==[0.,0.]
            assert all(e['completed_tests']==0 and e['ordinary_task_setup_assertion_evidence']['completed_task_readiness_setup_assertions']==4 for e in current['official_execution'].values())
            rows.append(dict(directory=str(directory),original_collection_status=c['status'],
                original_collection_fit_allowed=c['fit_allowed'],original_gate=c['head_pair_validity'],
                current_recomputed_gate=current,cost=c['aggregate_returned_tokens'],
                raw_rewards_unchanged=True,new_actor_calls=0,new_verifier_calls=0))
            example=(directory/'verifier/test-stdout.txt').read_text()
    assert rows and example is not None
    negatives=[]
    for kind in ['missing_stdout','missing_test_path','generic_setup_error','different_task','known_official_runtime_fault']:
        with tempfile.TemporaryDirectory(prefix='task-readiness-gate-')as tmp:
            base=Path(tmp);(base/'verifier').mkdir();target=task if kind!='different_task'else task.parent/'task_000001_e67d5628'
            (base/'config.json').write_text(json.dumps(dict(task=dict(path=str(target)))))
            (base/'verifier/reward.txt').write_text('0\n')
            text=example
            if kind=='missing_test_path':text='ERROR: file or directory not found: /tests/missing.py\nno tests ran in 0.01s\n'
            if kind=='generic_setup_error':text=example+'\nE       RuntimeError: Unrelated fixture/runtime failure\n'
            if kind=='known_official_runtime_fault':text=example+'\n/tests/test_final_state.py:62: UnboundLocalError\n'
            if kind!='missing_stdout':(base/'verifier/test-stdout.txt').write_text(text)
            result=official_verifier_evidence(base)
            assert result['valid']is False
            negatives.append(dict(case=kind,valid=result['valid'],faults=result.get('detected_faults'),reason=result.get('reason')))
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,
        public_instruction=str(task/'instruction.md'),archived_original_tests=str(task/'tests/test_final_state.py'),
        public_instruction_actor_readiness_requirement_confirmed=True,
        original_fixture_assertion_checks_actor_required_file=True,
        completed_original_setup_assertions=4,executed_test_bodies=0,
        rows=rows,negative_gates=negatives,original_collection_files_rewritten=False,
        raw_rewards_or_costs_rewritten=False,actor_calls=0,verifier_calls=0,VM_calls=0,
        heldout_read=False,scope='Narrow original task readiness assertion is genuine model failure R0; no generic waiver of pytest setup errors, no rescore/retry')
    output=ROOT/'artifacts/2a1_task_readiness_verifier_gate_review_20261012.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(output),passed=True,pairs=len(rows),negative_cases=len(negatives))))


if __name__=='__main__':main()
