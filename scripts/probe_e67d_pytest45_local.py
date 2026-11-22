"""Python3.10 tiny synthetic pytest compatibility probe; no task assertions."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent/artifacts/tmax_e67d_pytest45_local_diagnostic_20261011')
PY=ROOT/'venv/bin/python'
(ROOT/'test_synthetic.py').write_text('def test_builtin_fixture(tmp_path, monkeypatch):\n    monkeypatch.setenv("SYNTHETIC_DIAGNOSTIC", "1")\n    p = tmp_path / "x"\n    p.write_text("ok")\n    assert p.read_text() == "ok"\n')
report=dict(python='3.10.19 (native target3.10.12 separately required)',synthetic_only=True,model_calls=0,task_tests_read=False,attempts=[])
for name,flags in [('baseline',{}),('no_autoload',{'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1'}),('plain',{'PYTEST_ADDOPTS':'--assert=plain'}),('no_autoload_plain',{'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','PYTEST_ADDOPTS':'--assert=plain'})]:
 env=os.environ.copy()
 for key in ['http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','PYTHONPATH','PYTEST_ADDOPTS','PYTEST_DISABLE_PLUGIN_AUTOLOAD']:env.pop(key,None)
 env.update(flags)
 r=subprocess.run([str(PY),'-m','pytest',str(ROOT/'test_synthetic.py'),'-v'],cwd=ROOT,capture_output=True,text=True,env=env,timeout=60)
 (ROOT/(name+'.stdout')).write_text(r.stdout+r.stderr)
 report['attempts'].append(dict(name=name,flags=flags,return_code=r.returncode,passed='1 passed' in r.stdout,alias_lineno_failure='required field "lineno" missing from alias' in (r.stdout+r.stderr)))
(ROOT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
