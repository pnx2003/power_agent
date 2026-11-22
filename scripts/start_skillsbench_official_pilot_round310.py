"""Start the first real SkillsBench task using the official BenchFlow CLI."""
import json,shlex
from pathlib import Path
from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger
logger.remove()
D=Path('/cpfs01/pnx/power_agent/artifacts/skillsbench_official_round310_20261019')
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env');client=AgentBay();session=client.get(json.loads((D/'vm_probe.json').read_text())['session_id']).session
mirrors=json.dumps({'registry-mirrors':['https://docker.1panel.live','https://docker.m.daocloud.io']})
command='echo '+shlex.quote(mirrors)+' | sudo tee /etc/docker/daemon.json >/dev/null; sudo systemctl restart docker; echo DOCKER_READY'
r=session.command.run(command,timeout_ms=60000)
if not r.success:raise RuntimeError('Docker service configuration failed')
records=[]
for arm in ('base','thought05'):
 task='3d-scan-calc';path='/tmp/skillsbench-official/tasks/'+task;job='/tmp/skillsbench-official/jobs/'+arm+'-'+task+'-responses'
 cmd=['sudo','env','PATH=/tmp/skillsbench-official/env/bin:/usr/local/bin:/usr/bin:/bin','OPENAI_API_KEY=EMPTY','ANTHROPIC_API_KEY=EMPTY','PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/','UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/','NPM_CONFIG_REGISTRY=https://registry.npmmirror.com','/tmp/skillsbench-official/env/bin/bench','eval','run','--tasks-dir',path,'--agent','claude-agent-acp','--model','vllm/Qwen/Qwen3.5-35B-A3B','--sandbox','docker','--concurrency','1','--jobs-dir',job,'--skill-mode','with-skill','--skills-dir',path+'/environment/skills','--agent-env',f'BENCHFLOW_PROVIDER_BASE_URL=http://127.0.0.1:18811/{arm}/{task}/v1','--agent-env','BENCHFLOW_PROVIDER_API_KEY=EMPTY','--agent-env','NPM_CONFIG_REGISTRY=https://registry.npmmirror.com']
 script='unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; '+shlex.join(cmd)+'; echo $? > '+job+'.rc'
 launch='nohup bash -c '+shlex.quote(script)+' > '+job+'.log 2>&1 < /dev/null & echo $!'
 session.command.run('mkdir -p /tmp/skillsbench-official/jobs',timeout_ms=10000)
 r=session.command.run(launch,timeout_ms=10000);records.append(dict(arm=arm,task=task,command=cmd,pid_output=r.stdout,launched=r.success))
(D/'pilot_launch.json').write_text(json.dumps(dict(session_id=session.session_id,trials=records),ensure_ascii=False,indent=2)+'\n');print('Both official Claude Code task commands launched',flush=True)
