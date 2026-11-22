"""Verify a disposable container retains HF_ENDPOINT through Docker commit."""
import json
import os
from pathlib import Path
import re
import shlex

from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger


def main():
    logger.remove()
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for name in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(name, None)
    log = next(Path('jobs/exact-token-v64-uniform-remote147-unlimited-20260926').glob('count-dataset-tokens__*/trial.log'))
    session_id = re.search(r'\[agentbay\] session=(\S+)', log.read_text()).group(1)
    session = AgentBay().get(session_id).session
    session.link_url = ''
    session.token = ''
    with (log.parent / 'agent/cumulative_mcmc_events.jsonl').open() as stream:
        root = json.loads(stream.readline())
    source_image = f"harbor-branch-snapshot-{root['snapshot']}:latest"
    prefix = f'harbor-hf-mirror-probe-{os.getpid()}'
    image = prefix + ':latest'
    def run(command, check=True):
        result = session.command.execute_command(command, timeout_ms=90000)
        if check and result.exit_code:
            raise RuntimeError(result.output)
        return result.output
    try:
        run(f'sudo docker run -d --name {prefix} --network bridge '
            '--env HF_ENDPOINT=https://hf-mirror.com --entrypoint /bin/sh '
            f'{shlex.quote(source_image)} -c "sleep 300"')
        run(f'sudo docker commit {prefix} {image}')
        script = ('test "$HF_ENDPOINT" = https://hf-mirror.com && '
                  'printf "RESTORED_HF_ENDPOINT=%s\\n" "$HF_ENDPOINT" && '
                  'curl -fLsS --connect-timeout 5 --max-time 30 -o /dev/null '
                  '-w "mirror_model_api_http=%{http_code}\\n" '
                  '"$HF_ENDPOINT/api/models/Qwen/Qwen2.5-1.5B-Instruct"')
        output = run(f'sudo docker run --rm --name {prefix}-restored --network bridge '
                     f'--entrypoint /bin/sh {image} -c {shlex.quote(script)}')
        print(json.dumps({'session': session_id, 'result': output}), flush=True)
    finally:
        run(f'sudo docker rm -f {prefix}-restored {prefix}', check=False)
        run(f'sudo docker image rm {image}', check=False)


if __name__ == '__main__':
    main()
