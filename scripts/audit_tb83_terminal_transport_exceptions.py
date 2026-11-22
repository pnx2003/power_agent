"""Read-only two owned terminal sessions and original verifier evidence."""
import contextlib
import io
import json
import logging
import re
import shlex
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
TASKS=['circuit-fibsqrt','chess-best-move']


def safe_error(message):
    message=str(message or '')
    categories=[c for c in ['DEFAULT_SYS_ERROR','InvalidsdkContext.NotFound','PARAM_ERROR',
        'REFRESH_SESSION_IDLE_TIME_ERROR','NoValidSession','未找到有效Session','No alive session',
        'not found','not exist'] if c.lower() in message.lower()]
    return dict(observed_categories=categories, unspecified_error_present=bool(message))


def inspect_owned(row):
    from agentbay import AgentBay
    out=dict(session_id=row['session_id'], queried_owned_session_only=True,
             new_session_created=False, actor_calls=0, verifier_calls=0)
    try:
        client=AgentBay(); lookup=client.get(row['session_id'])
        out.update(lookup_success=bool(lookup.success),lookup_error=safe_error(lookup.error_message),
                   lookup_provider_code=getattr(lookup,'code',None),
                   lookup_request_id=getattr(lookup,'request_id',None))
        session=getattr(lookup,'session',None)
        if not lookup.success or session is None:
            out['final_filesystem_readback']='Unavailable through this current SDK lookup; absence versus lookup failure follows only observed categories'
            return out
        session.link_url=''; session.token=''
        result=session.command.run("sudo docker ps -a --format '{{.Names}}|{{.State}}|{{.Status}}'",timeout_ms=30000)
        text=getattr(result,'stdout',None) or getattr(result,'output',None) or ''
        out.update(readonly_docker_exit=getattr(result,'exit_code',None),container_rows=text.strip().splitlines(),
                   readonly_command_error=safe_error(getattr(result,'error_message',None)))
        names=[line.split('|')[0]for line in text.splitlines()]
        expected=row.get('original_container_name')
        out['original_container_present']=expected in names
        out['final_filesystem_readback']='Container inventory only; no actor resumed, no verifier or tests upload attempted'
        return out
    except Exception as error:
        out.update(lookup_exception_type=type(error).__name__,lookup_error=safe_error(str(error)))
        return out


def main():
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    progress=json.loads((ROOT/'artifacts/v83_progress_20261011.json').read_text())
    launch=json.loads((ROOT/'artifacts/v83_long_reply_launch_20261011.json').read_text())
    rows=[]
    for task in TASKS:
        entry=next(r for r in progress['tb21']['task_results']if r['task']==task)
        path=Path(entry['result']); result=json.loads(path.read_text()); trial=path.parent
        logpath=trial/'trial.log';log=logpath.read_text()
        sessions=re.findall(r'\[agentbay\] session=([^\s]+)',log)
        assert len(set(sessions))==1
        containers=re.findall(r'\[agentbay\] container ([^\s]+) started from',log)
        agent=result.get('agent_result')or{};power=(agent.get('metadata')or{}).get('cumulative_mcmc_power')or{}
        relevant=[dict(line=i+1,text=line)for i,line in enumerate(log.splitlines())if
            any(s in line for s in ['scoring in the live','AddTestsDirError:',
                'session deleted','session deletion failed','container cleanup failed','InvalidsdkContext.NotFound',
                '未找到有效Session'])]
        linked=[c for c in launch['cells']if task in c.get('tasks',[]) ]
        refill=[c for c in linked if 'infrastructure'in c.get('benchmark','') or 'refill'in c.get('job','')]
        checked_refill_files=[]
        for name in ['v83_additional_session_refills_20261011.json',
                     'v83_round12_session_refills_20261011.json',
                     'v83_session_infrastructure_refills_20261011.json']:
            refill_path=ROOT/'artifacts'/name
            if refill_path.exists():
                refill_data=json.loads(refill_path.read_text())
                checked_refill_files.append(dict(path=str(refill_path),
                    matching_cells=sum(c.get('task')==task for c in refill_data.get('cells',[]))))
        assert not any(c['matching_cells']for c in checked_refill_files)
        accepted=json.loads((trial/'agent/accepted_state.json').read_text())
        artifacts=json.loads((trial/'artifacts/manifest.json').read_text())
        files=[str(p)for p in(trial/'verifier').rglob('*')if p.is_file()]
        row=dict(task=task,result_path=str(path),trial_log=str(logpath),exception_file=str(trial/'exception.txt'),
            session_id=sessions[-1],original_container_name=containers[0]if containers else None,
            terminal_finished_at=result['finished_at'],agent_execution=result.get('agent_execution'),
            verifier_phase_span=result.get('verifier'),verifier_result=result.get('verifier_result'),
            actual_local_verifier_files=files,valid_official_reward_present=False,
            final_reported_exception_type=(result.get('exception_info')or{}).get('exception_type'),
            final_reported_exception_message=(result.get('exception_info')or{}).get('exception_message'),
            usage={k:agent.get(k)for k in['n_input_tokens','n_cache_tokens','n_output_tokens','cost_usd']},
            retained_state_published=power.get('retained_state_published'),
            sampler_stop_reason=power.get('sampler_stop_reason'),retained_turns=power.get('turns'),
            log_observed_error_categories=safe_error(log)['observed_categories'],log_stage_evidence=relevant,
            previous_infrastructure_refill_count_in_canonical_launch=len(refill),
            prior_refill_checked_files=checked_refill_files,
            local_accepted_state=dict(stage=accepted.get('stage'),checkpoint=accepted.get('checkpoint'),
                live_state_required=accepted.get('live_state_required'),turn_count=len(accepted.get('turns',[]))),
            local_artifact_download_manifest=artifacts,
            local_restorable_filesystem_available=False,
            linked_launch_cells=[{k:c.get(k)for k in['benchmark','job','pid','tasks','status']}for c in linked],
            prior_infrastructure_refill_seen=bool(refill))
        assert row['verifier_result']is None and not files
        if task=='chess-best-move':
            assert 'AddTestsDirError: Failed to add tests directory' in log
            row.update(actual_failure_stage='Original verifier test-directory upload failed before test execution; later deletion error masks it in result.exception_info',
                original_verifier_failure='InvalidsdkContext.NotFound uploading tests, three attempts, then Harbor AddTestsDirError',
                cleanup_only_failure=False,automatic_TTL_cause_proven=False)
        else:
            assert '[agentbay] session deleted'in log
            row.update(actual_failure_stage='Native sampler exit/publication unpause control-plane failure; branch cleanup also failed before verifier entry',
                original_verifier_failure='Verifier never entered',cleanup_reported_session_deleted=True,
                automatic_TTL_cause_proven=False,DEFAULT_SYS_ERROR_not_reclassified_as_NoValidSession=True)
        rows.append(row)
    # Suppress SDK stdout/stderr/logging; neither session object nor URL/key is
    # serialized. Only sanitized status categories and owned identifiers remain.
    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        with ThreadPoolExecutor(max_workers=2)as pool:checks=list(pool.map(inspect_owned,rows))
    for row,check in zip(rows,checks):
        row['current_owned_session_readback']=check
        row['current_sdk_confirms_session_not_found']=check.get('lookup_provider_code')=='InvalidMcpSession.NotFound'
        row['zero_actor_verifier_recovery_supported_by_current_evidence']=bool(
            check.get('lookup_success')and check.get('original_container_present')and row['retained_state_published'])
    report=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,actor_calls=0,
        verifier_calls=0,new_sessions=0,session_deletions=0,VM_state_mutated=False,
        owned_session_lookup_API_calls=2,
        refill_launched=False,valid_model_failures_retried=False,boundary4_files_modified=False,
        scope='Original terminal trial stage/cost/score evidence and current read-only SDK lookup of exactly two owned recorded sessions; provider TTL cause is not inferred')
    output=ROOT/'artifacts/tb83_terminal_transport_exception_audit_20261012.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(output),rows=[dict(task=r['task'],
        lookup=r['current_owned_session_readback'].get('lookup_success'),
        categories=r['current_owned_session_readback'].get('lookup_error'),
        score_present=False,previous_refill=r['prior_infrastructure_refill_seen'],
        zero_actor_recovery=r['zero_actor_verifier_recovery_supported_by_current_evidence'])for r in rows])))


if __name__=='__main__':main()
