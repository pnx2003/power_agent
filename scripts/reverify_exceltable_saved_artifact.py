"""Run original test functions on retained output; no actor or original score mutation."""
from datetime import datetime,timezone
import importlib.util
import inspect
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT/'artifacts/skills_offline_verifier_deps_20261011'))
import pandas
import openpyxl


def main():
    task=ROOT/'artifacts/v83_skillsbench_tasks_20261011/exceltable-in-ppt'
    script=task/'tests/test_outputs.py'
    original=Path('/cpfs01/pnx/skillsbench/tasks/exceltable-in-ppt/verifier/test_outputs.py')
    assert script.read_bytes()==original.read_bytes()
    manifest=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in manifest['cells'] if c['task']=='exceltable-in-ppt')
    result_path=next(Path(cell['job']).glob('*/result.json'));result=json.loads(result_path.read_text())
    output=result_path.parent/'verifier/results.pptx';assert output.is_file()
    spec=importlib.util.spec_from_file_location('official_exceltable_retained_output',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.INPUT_FILE=str(task/'environment/input.pptx');module.RESULT_FILE=str(output)
    checks=[]
    for name,function in inspect.getmembers(module,inspect.isfunction):
        if not name.startswith('test_'):continue
        try:function();checks.append(dict(test=name,passed=True))
        except Exception as error:checks.append(dict(test=name,passed=False,error_type=type(error).__name__,message=str(error)))
    assert len(checks)==8
    out=dict(at=datetime.now(timezone.utc).isoformat(),task=cell['task'],original_result=str(result_path),official_test_script=str(script),official_test_code_unchanged=True,saved_original_output=str(output),original_input=str(task/'environment/input.pptx'),actor_rerun=False,original_result_modified=False,original_reported_reward=result['verifier_result']['rewards'],original_actor_usage={k:result['agent_result'].get(k) for k in ['n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd']},tests=checks,tests_passed=sum(c['passed'] for c in checks),tests_total=len(checks),independent_offline_corrected_reward=int(all(c['passed'] for c in checks)),library_versions=dict(pandas=pandas.__version__,openpyxl=openpyxl.__version__),python_version=sys.version.split()[0],scope='Unmodified official test functions, with their two artifact path constants mapped to the original local input and retained original actor output. No actor or tests code changes, no mutation of original reward. Separate native fresh-VM full official verifier proof is pending.')
    (ROOT/'artifacts/skills_exceltable_offline_reverification_20261011.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
