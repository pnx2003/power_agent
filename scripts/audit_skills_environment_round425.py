"""Read-only inspection of owned build workers; SDK output stays private."""
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from power_agent.agentbay_key_pool_round395 import install
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
logger.disable('agentbay')
for key in list(os.environ):
    if key.lower() in ['http_proxy', 'https_proxy', 'all_proxy']:
        os.environ.pop(key)
RUN = ROOT / 'artifacts/skills_environment_round425_20261030'
CODE = '''import json,pathlib,subprocess,time
out={}
for name,cmd in [('disk',['df','-h','/']),('images',['sudo','docker','images','--format','{{.Repository}} {{.Tag}} {{.Size}}']),('containers',['sudo','docker','ps','--format','{{.Names}} {{.Status}}'])]:
 try:out[name]=subprocess.run(cmd,capture_output=True,text=True,timeout=15).stdout[-6000:]
 except Exception as e:out[name]=type(e).__name__
logs=sorted(pathlib.Path('/tmp/skillsbench-official/jobs').glob('*.log'),key=lambda p:p.stat().st_mtime,reverse=True)
out['build_logs']=[{'file':p.name,'age':round(time.time()-p.stat().st_mtime),'tail':'\\n'.join(p.read_text(errors='replace').splitlines()[-12:])} for p in logs[:1]]
package=pathlib.Path('/tmp/skillsbench-official/env/lib')
found=[]
for p in package.glob('python*/site-packages/benchflow/**/*.py'):
 text=p.read_text(errors='replace')
 for i,line in enumerate(text.splitlines()):
  if 'timeout' in line.lower() and any(t in line.lower() for t in ['build','setup','start','600','900']):found.append([str(p.relative_to(package)),i+1,line.strip()])
out['setup_timeout_sources']=found[:35]
print(json.dumps(out))
'''


def inspect(target):
    row = dict(role=target['role'], task=target['task'])
    try:
        keys = json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys']
        result = AgentBay(api_key=keys[0]).get(target['session_id'])
        if not result.session:
            return dict(row, error='session_unavailable')
        response = result.session.command.run('python3 -c ' + shlex.quote(CODE), timeout_ms=60000)
        if response.success:
            row['inspection'] = json.loads(response.output)
        else:
            row['error'] = 'inspection_command_failed'
    except Exception as error:
        row['error'] = type(error).__name__
    return row


if __name__ == '__main__':
    targets = json.loads((RUN / 'private/targets.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(inspect, targets))
    (RUN / 'inspection.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
