"""Run an eight-task diagnostic, then reuse it and run the other 81 tasks.

Pilot uses spare inference slots beside the final T1 tasks. The remainder
starts only when both pilot and previous T1 job are complete. The health gate
uses sampler mechanics, never benchmark reward/accuracy.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from scripts.queue_token_temperature_sweep import finished_full_job
from scripts.analyze_v68_results import result_metadata


def command_matches_job(commandline, job_name):
    args = commandline.split('\0')
    if job_name in args:
        return True
    if '--config-plan' in args:
        config_path = Path(args[args.index('--config-plan') + 1])
        return json.loads(config_path.read_text()).get('job_name') == job_name
    return False


def process_runs_job(pid, job):
    try:
        commandline = Path(f'/proc/{pid}/cmdline').read_text()
    except FileNotFoundError:
        return False
    return command_matches_job(commandline, job.name)


def pilot_health(job, require_public_evidence=False):
    checked = 0
    unknown_cancelled_usage = 0
    grounded_reviews = 0
    for path in job.glob('*/result.json'):
        meta = result_metadata(path)
        events = path.parent / 'agent/action_pool_events.jsonl'
        if not events.exists():
            continue  # environment setup failures have no agent events
        selected = 0
        for line in events.open():
            e = json.loads(line)
            if e['event'] == 'optional_candidate_failed':
                unknown_cancelled_usage += 1
            if e['event'] == 'public_evidence_review':
                grounded_reviews += any(v != 1 for v in e['multipliers'].values())
            if e['event'] != 'action_selected':
                continue
            selected += 1
            incumbent = e['incumbent_generated_tokens']
            proposals = e['proposal_generated_tokens']
            if proposals > min(3*incumbent, 65536):
                return dict(ok=False, reason='decode_ledger_limit_exceeded', task=meta['task'])
        if selected:
            checked += 1
    # Require most trials to exercise the sampler, regardless of their reward.
    return dict(ok=checked >= 6 and (not require_public_evidence or grounded_reviews > 0),
                tasks_with_selected_actions=checked, grounded_reviews=grounded_reviews,
                optional_calls_without_returned_usage=unknown_cancelled_usage,
                reward_used_for_gate=False)


def run(plan_path):
    plan = json.loads(plan_path.read_text())
    state_path = Path(plan['state_file'])
    state = dict(status='starting_pilot', stages=[], previous_job=plan['previous_job'])

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        temp = state_path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2)+'\n')
        temp.replace(state_path)

    save()
    for stage in plan['stages']:
        if stage['kind'] == 'remaining':
            state['status'] = 'waiting_previous_T1'
            save()
            while process_runs_job(plan['previous_pid'], Path(plan['previous_job'])):
                time.sleep(30)
            if not finished_full_job(Path(plan['previous_job'])):
                state['status'] = 'blocked_previous_T1_incomplete'
                save()
                return
        attached_pid = stage.get('attach_running_pid')
        process = None
        if attached_pid is None:
            command = ['bash', plan['runner'], '--config-plan', stage['config_plan'], '--run']
            with Path(stage['log']).open('ab') as output:
                process = subprocess.Popen(command, cwd=plan['root'], start_new_session=True,
                                           stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
            attached_pid = process.pid
            Path(stage['log']).with_suffix('.pid').write_text(str(attached_pid)+'\n')
        record = dict(kind=stage['kind'], job=stage['job'], pid=attached_pid, status='running')
        state['stages'].append(record)
        state.update(status='running_'+stage['kind'], current_job=stage['job'])
        save()
        if process is not None:
            while process.poll() is None:
                time.sleep(30)
        else:
            while process_runs_job(attached_pid, Path(stage['job'])):
                time.sleep(30)
        record['returncode'] = process.returncode if process is not None else None
        if record['returncode'] or not finished_full_job(Path(stage['job'])):
            state['status'] = 'blocked_'+stage['kind']+'_incomplete'
            record['status'] = 'failed_or_incomplete'
            save()
            return
        record['status'] = 'completed'
        if stage['kind'] == 'pilot':
            record['health'] = pilot_health(Path(stage['job']), plan['arm'] == 'evidence')
            if not record['health']['ok']:
                state['status'] = 'blocked_pilot_sampler_health'
                save()
                return
        save()
    state['status'] = 'completed_89_tasks'
    save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    run(p.parse_args().plan)
