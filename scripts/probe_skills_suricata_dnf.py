"""Zero-model native proof for original Suricata image + required DNF tools."""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor.agents.terminus_2.tmux_session import TmuxSession
from power_agent.skillsbench_suricata_dnf_environment import SkillsBenchSuricataDNFArchiveEnvironment

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts'/os.environ.get('SKILLS_SURICATA_NATIVE_OUTPUT', 'skills_suricata_dnf_native_proof_20261012.json')

async def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(k,None)
    logger.remove();logger.disable('agentbay')
    name='suricata-custom-exfil'
    manifest=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in manifest['cells'] if c['task']==name)
    cfg=json.loads(Path(cell['config']).read_text())
    task=Task(ROOT/'artifacts/v83_skillsbench_tasks_20261011'/name)
    originals={p:p.read_bytes() for d in (task.paths.environment_dir,task.paths.tests_dir) for p in d.rglob('*') if p.is_file()}
    expected=json.loads((ROOT/'artifacts/skills_public_image_cache_20261011/suricata-custom-exfil-v1.1/config.json').read_text())['config']
    report=dict(at=datetime.now(timezone.utc).isoformat(),task=name,phase='preparing_fresh_native_VM',actor_calls=0,model_calls=0,VM_calls=1,proxies_unset=True,passed=False,benchmark_reward_claim=False)
    def phase(label):
        report['phase']=label
        report.setdefault('stages',[]).append(dict(phase=label,at=datetime.now(timezone.utc).isoformat()))
        OUT.write_text(json.dumps(report,indent=2)+'\n')
    baseline='suricata-original-public-baseline'
    class Observed(SkillsBenchSuricataDNFArchiveEnvironment):
        async def _create_session_with_backoff(self):
            session=await super()._create_session_with_backoff()
            report['native_session_id']=session.session_id;phase('native_VM_allocated')
            return session
        async def _pull_image(self,image):
            phase('transporting_cached_original_public_image')
            await super()._pull_image(image);phase('original_public_image_imported')
        async def _run_container(self,image):
            res=await self._vm_exec('sudo docker image inspect --format '+shlex.quote('{{json .Config}}')+' '+shlex.quote(image),timeout_sec=30)
            actual=json.loads(res.stdout)
            report['original_command_config']={k:actual.get(k) for k in ('Cmd','Entrypoint','WorkingDir')}
            report['original_command_config_preserved']=all(actual.get(k)==expected.get(k) for k in ('Cmd','Entrypoint','WorkingDir'))
            assert report['original_command_config_preserved']
            res=await self._vm_exec('sudo docker create --name '+baseline+' '+shlex.quote(image),timeout_sec=30)
            assert res.return_code==0
            phase('original_sleep_CMD_and_task_scoped_DNF_preparation')
            await super()._run_container(image)
            phase('original_container_started_DNF_tools_ready')
    paths=TrialPaths(ROOT/'artifacts/skills_suricata_dnf_native_control_20261012');paths.trial_dir.mkdir(parents=True,exist_ok=True)
    env=Observed(environment_dir=task.paths.environment_dir,environment_name='suricata-dnf-native-control',session_id='suricata-dnf-native-control-20261012',trial_paths=paths,task_env_config=task.config.environment,**cfg['environment']['kwargs'])
    phase('preparing_fresh_native_VM')
    try:
        async with asyncio.timeout(3000):
            await env.start(force_build=False)
            phase('checking_original_public_pcaps_rules_and_versions')
            directory='/tmp/suricata-public-proof'
            commands=['set -e', 'mkdir -p '+directory+'/original '+directory+'/prepared']
            for label,container in [('original',baseline),('prepared',env._container_name)]:
                for fixture in ['pcaps','suricata.yaml','local.rules']:
                    commands.append('sudo docker cp '+shlex.quote(container+':/root/'+fixture)+' '+directory+'/'+label+'/')
            copied=await env._vm_exec('\n'.join(commands),timeout_sec=180);assert copied.return_code==0
            compare="""from pathlib import Path
import json
root=Path('/tmp/suricata-public-proof')
a={p.relative_to(root/'original'):p for p in (root/'original').rglob('*') if p.is_file()}
b={p.relative_to(root/'prepared'):p for p in (root/'prepared').rglob('*') if p.is_file()}
missing=[str(p) for p in set(a)-set(b)]
changed=[str(p) for p in set(a)&set(b) if a[p].read_bytes()!=b[p].read_bytes()]
extra=[str(p) for p in set(b)-set(a)]
print(json.dumps(dict(files=len(a),missing=missing,changed=changed,extra=extra,byte_equal=bool(a) and not(missing or changed or extra))))
"""
            # docker cp preserves the original root-owned 0600 YAML. Compare
            # as root without loosening its permissions or task fixtures.
            res=await env._vm_exec('sudo python3 -c '+shlex.quote(compare),timeout_sec=120)
            report['public_fixture_compare_control_result']=dict(return_code=res.return_code,stdout=res.stdout,stderr=re.sub(r'https?://\S+','[network_endpoint]',res.stderr or ''))
            assert res.return_code == 0 and res.stdout, report['public_fixture_compare_control_result']
            report['public_fixtures']=json.loads(res.stdout)
            tool='set -e\nsuricata -V\npython3 --version\n/root/.local/bin/uv --version\n/usr/local/bin/uv --version'
            original=await env._vm_exec('sudo docker run --rm '+shlex.quote(task.config.environment.docker_image)+' bash -lc '+shlex.quote(tool),timeout_sec=60)
            prepared=await env.exec(tool,timeout_sec=60)
            report['original_versions']=original.stdout;report['prepared_versions']=prepared.stdout
            report['tool_versions_preserved']=original.return_code==prepared.return_code==0 and original.stdout==prepared.stdout and '7.0.11' in prepared.stdout
            tools=await env.exec('set -e; rpm -q tmux asciinema; tmux -V; asciinema --version; command -v curl; test -L /verifier; test ! -f /verifier/test_outputs.py; echo SURICATA_ORIGINAL_FIXTURES_AND_TOOLS_READY',timeout_sec=60)
            report['Harbor_tools_and_mapping_stdout']=tools.stdout
            report['Harbor_tools_and_mapping_ready']=tools.return_code==0 and 'SURICATA_ORIGINAL_FIXTURES_AND_TOOLS_READY' in tools.stdout
            phase('actual_Harbor_TmuxSession_start_send_capture_stop')
            tmux=TmuxSession(session_name='suricata-native-tool-proof',environment=env,logging_path=Path('/logs/agent'),local_asciinema_recording_path=None,remote_asciinema_recording_path=None)
            await tmux.start()
            await tmux.send_keys(["printf '%s\\n' SURICATA_NATIVE_TMUX_COMMAND_OK",'Enter'],min_timeout_sec=1)
            pane=await tmux.capture_pane()
            await tmux.stop()
            report['native_TmuxSession_capture']=pane[-3000:]
            report['actual_Harbor_TmuxSession_roundtrip_ready']=any(line.strip() == 'SURICATA_NATIVE_TMUX_COMMAND_OK' for line in pane.splitlines())
            report['original_task_source_and_tests_byte_equal']=all(p.read_bytes()==b for p,b in originals.items())
            report['passed']=all(report[k] for k in ('original_command_config_preserved','tool_versions_preserved','Harbor_tools_and_mapping_ready','actual_Harbor_TmuxSession_roundtrip_ready','original_task_source_and_tests_byte_equal')) and report['public_fixtures']['byte_equal']
            phase('completed')
    except Exception as e:
        report.update(error_type=type(e).__name__,error_message=re.sub(r'https?://\S+','[network_endpoint]',str(e))[-2000:]);phase('native_proof_failed')
    finally:
        await env.stop(delete=True);report['cleanup_complete']=True;report['ended_at']=datetime.now(timezone.utc).isoformat();OUT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report.get(k) for k in ('phase','passed','cleanup_complete')}),flush=True)

if __name__=='__main__':asyncio.run(main())
