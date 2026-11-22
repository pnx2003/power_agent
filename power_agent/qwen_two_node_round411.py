"""Route retired Qwen services to the surviving local, identical model."""
from urllib.parse import urlsplit
import json
from pathlib import Path
import tomllib

LOCAL = 'http://127.0.0.1:18600'
RETIRED = {'109.22.128.147', '109.22.128.160', '109.22.128.168'}
ROUTE = Path('/cpfs01/pnx/power_agent/artifacts/temporary_qwen_round415_20261029/routing.json')


def retired(endpoint):
    parsed = urlsplit(endpoint)
    if ROUTE.exists() and parsed.hostname in json.loads(ROUTE.read_text()).get('revived_hosts', []):
        return False
    return parsed.hostname in RETIRED and parsed.port == 18600


def endpoints(values):
    return list(dict.fromkeys(LOCAL if retired(value) else value for value in values))


def job_routes(job):
    result = dict(job)
    if 'endpoint' in result:
        result['endpoint'] = endpoints([result['endpoint']])[0]
    if 'endpoints' in result:
        result['endpoints'] = endpoints(result['endpoints'])
    route=ROUTE
    if route.exists() and result.get('benchmark')=='terminalbench':
        config=json.loads(route.read_text())
        choices=config.get('paper_terminal_endpoints',{}).get(result.get('policy'))
        if choices:
            if result.get('policy')=='sentry_author' and '_stream' in result.get('id',''):
                choices=[choices[int(result['id'].rsplit('_stream',1)[1])%len(choices)]]
            result.update(endpoint=choices[0],endpoints=choices)
            if result.get('policy')!='sentry_author':
                result['concurrency']=12
                result['environment_preparation_limit']=24
                # Public task budgets only; never sort by observed rewards.
                task_root=Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
                def duration(task):
                    file=task_root/task/'task.toml'
                    if not file.exists():return 3600,task
                    data=tomllib.loads(file.read_text())
                    return data.get('agent',{}).get('timeout_sec',3600),task
                result['tasks']=sorted(result.get('tasks',[]),key=duration)
    return result
