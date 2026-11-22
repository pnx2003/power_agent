"""Read-only actual offline refill lifecycle and current native network evidence."""
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shlex
from scripts.diagnose_live_skills_pulls import ROOT,AgentBay,alive

TARGET=ROOT/'artifacts/skills_offline_refill_live_observation_20261011.json'

def main():
    manifest=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in manifest['cells'] if c['task']=='bike-rebalance')
    text=Path(cell['log']).read_text(errors='replace')
    paths=list(Path(cell['job']).glob('*/result.json'))
    result=json.loads(paths[0].read_text()) if paths else None
    if result is not None:
        result=dict(result_path=str(paths[0]),agent_execution=result.get('agent_execution'),verifier_result=result.get('verifier_result'),exception_info=result.get('exception_info'),actor_usage={k:(result.get('agent_result') or {}).get(k) for k in ['n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd']})
    out=dict(at=datetime.now(timezone.utc).isoformat(),read_only=True,live_tasks_modified=False,task=cell['task'],pid=cell.get('pid'),status=cell['status'],process_alive=alive(cell.get('pid')),source_log=cell['log'],job=cell['job'],offline_refill_count=cell.get('offline_package_setup_refill'),original_actor_timeout_sec=cell['agent_timeout_sec'],original_verifier_timeout_sec=cell['verifier_timeout_sec'],native_image_ready='[skills-archive] native image ready' in text,preparation_only_bridge_started='[skills-prepare-network] temporary package-only bridge attached' in text,original_no_network_restored_marker='[skills-prepare-network] original no-network policy restored before actor startup' in text,verifier_directory_mapping_marker='[skills-verifier] official /verifier path mapped' in text,actor_event_file_exists=bool(list(Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))),terminal_result=result)
    ids=re.findall(r'\[agentbay\] session=(\S+)',text)
    if ids and out['process_alive']:
        response=AgentBay().get(ids[-1]);out['vm_lookup_success']=response.success
        if response.success:
            session=response.session;session.link_url='';session.token=''
            ps=session.command.execute_command("sudo docker ps -a --filter name=harbor- --format '{{.Names}}|{{.Status}}'",timeout_ms=30000)
            names=(ps.output or '').strip().splitlines();out['native_container_states']=names
            targets=' '.join(shlex.quote(n.split('|',1)[0]) for n in names)
            if targets:
                network=session.command.execute_command('sudo docker inspect -f '+shlex.quote('{{.Name}} activeNetworks={{json .NetworkSettings.Networks}} paused={{.State.Paused}}')+' '+targets,timeout_ms=30000)
                out['native_network_evidence']=network.output
                attachments=[]
                for line in (network.output or '').splitlines():
                    if 'activeNetworks=' in line:
                        attachments.append(json.loads(line.split('activeNetworks=',1)[1].rsplit(' paused=',1)[0]))
                out['all_actor_containers_have_no_external_network']=bool(attachments) and all(set(n)<= {'none'} for n in attachments)
            if len(names)==1 and '(Paused)' not in names[0] and not out['actor_event_file_exists']:
                name=shlex.quote(names[0].split('|',1)[0]);command="echo UPDATE_LOG; tail -8 /tmp/harbor-apt-update.log; echo INSTALL_LOG; tail -8 /tmp/harbor-apt-install.log; if test -f /tmp/harbor-package-setup.ready; then echo PACKAGE_SETUP_READY; else echo PACKAGE_SETUP_NOT_READY; fi"
                check=session.command.execute_command('sudo docker exec '+name+' sh -c '+shlex.quote(command),timeout_ms=30000)
                out['actual_package_stage_evidence']=check.output
    TARGET.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ['terminal_result','native_network_evidence','actual_package_stage_evidence']}))

if __name__=='__main__':main()
