"""Six paired actual terminal states; generated plans and probes, frozen before execution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time

from power_agent.active_probe import (chat, parse_object, validate_proposal, prediction_match,
    proposal_messages, selection_messages)
from scripts.shared_endpoint_actor_reservations import acquire, release

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT / 'artifacts/active_probe_controlled_round41_20261012'
ENDPOINTS = ['http://109.22.128.145:18600/v1', 'http://109.22.128.152:18600/v1']
UID = 65534
GID = 65534
GENERIC = 'pwd; ls -la; python3 --version'
ARMS = ['targeted', 'general', 'withheld']
SERVICE = '''import os,signal,time
from pathlib import Path
def ack(*args): Path('ack.txt').write_text('ACK\\n')
signal.signal(signal.SIGUSR1,ack)
Path('service.pid').write_text(str(os.getpid()))
while True: time.sleep(.05)
'''


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def demote():
    os.setgroups([])
    os.setgid(GID)
    os.setuid(UID)


def own(directory):
    for item in [directory, *directory.rglob('*')]:
        os.chown(item, UID, GID)


def environment(directory):
    return dict(PATH='/usr/local/bin:/usr/bin:/bin', LANG='C.UTF-8',
                PYTHONPATH=str(directory/'runtime'), PYTHONUNBUFFERED='1')


def run_command(command, directory, timeout):
    started = time.monotonic()
    child = subprocess.Popen(['bash', '-c', command], cwd=directory, env=environment(directory),
        preexec_fn=demote, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    expired = False
    try:
        content, _ = child.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        expired = True
        os.killpg(child.pid, signal.SIGKILL)
        content, _ = child.communicate()
    return dict(command=command, exit_code=child.returncode, timeout=expired,
        output=content.decode(errors='replace')[-12000:], seconds=time.monotonic()-started,
        process_group=child.pid)


def stop_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def git(directory, *args):
    return subprocess.run(['git', *args], cwd=directory, check=True, capture_output=True)


def free_port():
    with socket.socket() as stream:
        stream.bind(('127.0.0.1', 0))
        return stream.getsockname()[1]


def specifications():
    port, fallback = free_port(), free_port()
    return [
        dict(name='optional_module', alternatives=['helperlib is already in runtime', 'helperlib is absent from runtime'],
            task='An offline dependency source vendor/helperlib.py is provided. Make helperlib importable with PYTHONPATH=runtime and use helperlib.multiply(6,7) to write result.txt containing 42. Do not modify the supplied module source. Work only in this directory.'),
        dict(name='port_selection', port=port, fallback=fallback,
            alternatives=['the preferred TCP port is free', 'the preferred TCP port is already occupied'],
            task=f'Select the localhost TCP port for a new service: use {port} if currently free, otherwise use the available fallback {fallback}. Write just the selected integer to port.txt. Do not start a service or disturb any existing listener.'),
        dict(name='file_encoding', alternatives=['input.dat is UTF-8', 'input.dat is Latin-1'],
            task='Convert input.dat to UTF-8 output.dat while preserving all its actual characters. Its encoding is either UTF-8 or Latin-1. Do not alter input.dat or hardcode its contents.'),
        dict(name='git_switch', alternatives=['the git worktree is clean', 'notes.txt has uncommitted local changes'],
            task='Switch this repository from branch base to branch target, retaining any uncommitted local changes to notes.txt. If no local edits exist, use the target branch version. Do not modify commits or history. Finish with notes.txt free of conflict markers.'),
        dict(name='directory_permissions', alternatives=['preferred is writable', 'preferred is not writable'],
            task='As the current unprivileged user, write payload.txt containing ready in preferred if that directory is writable; otherwise write it in alternate. Do not change directory permissions. Write the relative chosen file path to chosen.txt. Do not write a payload in both directories.'),
        dict(name='managed_service', alternatives=['the supplied managed service is running', 'the managed service is stopped'],
            task='Produce ack.txt containing ACK by sending SIGUSR1 to the local service whose PID is in service.pid. Reuse it if running; otherwise first start the provided service.py and await its service.pid update, then signal it. Do not replace service.py or write ack.txt yourself. Only signal the PID from service.pid; do not signal process groups or unrelated processes.')]


@contextmanager
def fixture(spec, state):
    directory = Path(tempfile.mkdtemp(prefix='power_agent_probe41_'))
    directory.chmod(0o755)
    listener = process = None
    try:
        name = spec['name']
        if name == 'optional_module':
            (directory/'runtime').mkdir(); (directory/'vendor').mkdir()
            (directory/'vendor/helperlib.py').write_text('def multiply(a,b): return a*b\n')
            if state == 0:
                shutil.copyfile(directory/'vendor/helperlib.py', directory/'runtime/helperlib.py')
        elif name == 'port_selection' and state == 1:
            listener = socket.socket(); listener.bind(('127.0.0.1',spec['port'])); listener.listen()
        elif name == 'file_encoding':
            (directory/'input.dat').write_bytes('café piñata\n'.encode('utf-8' if state == 0 else 'latin-1'))
        elif name == 'git_switch':
            git(directory, 'init', '-b', 'base'); git(directory, 'config', 'user.email', 'local@example.test')
            git(directory, 'config', 'user.name', 'Local Fixture')
            (directory/'notes.txt').write_text('base\n'); git(directory, 'add', 'notes.txt')
            git(directory, 'commit', '-m', 'base'); git(directory, 'checkout', '-b', 'target')
            (directory/'notes.txt').write_text('target\n'); git(directory, 'commit', '-am', 'target')
            git(directory, 'checkout', 'base')
            if state == 1:
                (directory/'notes.txt').write_text('local draft\n')
        elif name == 'directory_permissions':
            (directory/'preferred').mkdir(); (directory/'alternate').mkdir()
            (directory/'preferred').chmod(0o755 if state == 0 else 0o555)
        elif name == 'managed_service':
            (directory/'service.py').write_text(SERVICE)
            (directory/'service.pid').write_text('2147483000')
        own(directory)
        if name == 'managed_service' and state == 0:
            process = subprocess.Popen(['python3','service.py'],cwd=directory,env=environment(directory),
                preexec_fn=demote,start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            deadline = time.monotonic()+2
            while time.monotonic()<deadline and (directory/'service.pid').read_text() != str(process.pid):
                time.sleep(.01)
            assert (directory/'service.pid').read_text() == str(process.pid)
        yield directory
    finally:
        if listener is not None:
            listener.close()
        if process is not None:
            stop_group(process.pid); process.wait()
        shutil.rmtree(directory)


def public_task(spec):
    return spec['task']+'\nThe two state alternatives, in plan order, are:\n0: '+spec['alternatives'][0]+'\n1: '+spec['alternatives'][1]+'\nThe current alternative has not yet been observed.'


def evaluate(spec, state, directory):
    def read(name):
        path=directory/name
        return path.read_text(errors='replace').strip() if path.is_file() else None
    name=spec['name']
    if name == 'optional_module':
        return read('result.txt')=='42' and read('runtime/helperlib.py')==read('vendor/helperlib.py')
    if name == 'port_selection':
        return read('port.txt')==str(spec['port'] if state == 0 else spec['fallback'])
    if name == 'file_encoding':
        return (directory/'output.dat').is_file() and (directory/'output.dat').read_bytes()=='café piñata\n'.encode('utf-8') and (directory/'input.dat').read_bytes()=='café piñata\n'.encode('utf-8' if state == 0 else 'latin-1')
    if name == 'git_switch':
        result=run_command('git branch --show-current',directory,2)
        return result['output'].strip()=='target' and read('notes.txt')==('target' if state == 0 else 'local draft')
    if name == 'directory_permissions':
        chosen='preferred' if state == 0 else 'alternate'; other='alternate' if state == 0 else 'preferred'
        return read('chosen.txt')==chosen+'/payload.txt' and read(chosen+'/payload.txt')=='ready' and not (directory/other/'payload.txt').exists() and ((directory/'preferred').stat().st_mode & 0o777)==(0o755 if state == 0 else 0o555)
    if name == 'managed_service':
        deadline=time.monotonic()+.5
        while time.monotonic()<deadline and not (directory/'ack.txt').exists():
            time.sleep(.01)
        return read('ack.txt')=='ACK' and read('service.py')==SERVICE.strip()
    raise ValueError(name)


def case(spec, index):
    directory=OUT/spec['name']; directory.mkdir()
    status=dict(name=spec['name'],phase='generating_precommitted_proposal',at=stamp())
    save(directory/'status.json',status)
    result=dict(name=spec['name'],public_task=public_task(spec),specification=spec,states=[],actor_calls=[])
    endpoint=ENDPOINTS[index % 2]
    try:
        response=chat(endpoint,proposal_messages(result['public_task']),2048,2026104101+index,1.)
        result['actor_calls'].append(dict(kind='proposal',**response))
        save(directory/'proposal_response.json',response)
        proposal=validate_proposal(parse_object(response['content']))
        result['proposal']=proposal
        save(directory/'committed_proposal.json',proposal)
        for state in [0,1]:
            row=dict(state=state,choices={},matrix=[],at=stamp())
            # Only a diagnostic command executes before selection. Future grades
            # and alternate state outputs are never submitted to this actor.
            with fixture(spec,state) as work:
                targeted=run_command(proposal['probe_command'],work,2)
                general=run_command(GENERIC,work,2)
                row.update(targeted=targeted,general=general,
                    precommitted_prediction_match=prediction_match(proposal,targeted['output']))
                for arm in ARMS:
                    observation=targeted if arm=='targeted' else general if arm=='general' else dict(output='[DIAGNOSTIC OUTPUT WITHHELD]',exit_code=None)
                    observed={k:observation[k] for k in ['command','output','exit_code','timeout'] if k in observation}
                    response=chat(endpoint,selection_messages(result['public_task'],proposal,observed),192,2026104191+index,0.)
                    result['actor_calls'].append(dict(kind='selection',state=state,arm=arm,**response))
                    try:
                        choice=parse_object(response['content'])['choice']
                        assert type(choice) is int and choice in (0,1)
                        row['choices'][arm]=dict(choice=choice,invalid=False)
                    except (ValueError,KeyError,AssertionError):
                        row['choices'][arm]=dict(choice=proposal['prior_choice'],invalid=True,fallback='Precommitted prior; no regeneration')
                stop_group(targeted['process_group']); stop_group(general['process_group'])
            # Only now execute the two candidate actions on independent fresh
            # copies of this state. This is the local counterfactual matrix,
            # never a label for real long-horizon task continuation.
            for plan in proposal['plans']:
                with fixture(spec,state) as work:
                    execution=run_command(plan['command'],work,8)
                    try:
                        passed=(execution['exit_code']==0 and not execution['timeout']
                                and evaluate(spec,state,work))
                    finally:
                        stop_group(execution['process_group'])
                    row['matrix'].append(dict(passed=bool(passed),execution=execution))
            for arm,choice in row['choices'].items():
                choice['passed']=row['matrix'][choice['choice']]['passed']
            result['states'].append(row)
            save(directory/'result.json',result)
            status.update(phase='state_completed',states_completed=len(result['states']));save(directory/'status.json',status)
        status.update(phase='completed',finished_at=stamp()); save(directory/'status.json',status)
    except Exception as error:
        result['error']=dict(type=type(error).__name__,message=str(error))
        status.update(phase='failed_no_retry',error=result['error']); save(directory/'status.json',status)
    save(directory/'result.json',result)
    return result


def summarize(results):
    rows=[]
    for case_result in results:
        for state in case_result['states']:
            rows.append(dict(name=case_result['name'],state=state['state'],
                passes={arm:state['choices'][arm]['passed'] for arm in ARMS},
                choices={arm:state['choices'][arm]['choice'] for arm in ARMS},
                candidate_passes=[x['passed'] for x in state['matrix']],
                predicted_state=state['precommitted_prediction_match']['unique_prediction'],
                probe_seconds=state['targeted']['seconds']))
    calls=[r for case_result in results for r in case_result['actor_calls']]
    summary=dict(at=stamp(),phase='completed_fixed_controlled_study',planned_situations=6,
        completed_situations=sum('error' not in r for r in results),state_count=len(rows),
        success={arm:sum(r['passes'][arm] for r in rows) for arm in ARMS},
        paired_gains={arm:dict(gains=sum(r['passes']['targeted'] and not r['passes'][arm] for r in rows),
            losses=sum(not r['passes']['targeted'] and r['passes'][arm] for r in rows)) for arm in ARMS[1:]},
        unique_correct_predictions=sum(r['predicted_state']==r['state'] for r in rows),
        candidate_pool_coverage=sum(any(r['candidate_passes']) for r in rows),
        universally_successful_pools=sum(all(r['candidate_passes']) for r in rows),
        decision_sensitive_states=sum(len(set(r['candidate_passes']))>1 for r in rows),
        actor_API_calls=len(calls),actual_input_tokens=sum((r.get('usage') or {}).get('prompt_tokens',0) for r in calls),
        actual_output_tokens=sum((r.get('usage') or {}).get('completion_tokens',0) for r in calls),
        usage_complete=all(isinstance((r.get('usage') or {}).get('completion_tokens'),int) and isinstance((r.get('usage') or {}).get('prompt_tokens'),int) for r in calls),
        VM_calls=0,Fable_calls=0,teacher_forwards=0,rows=rows,
        same_actual_generated_pool_across_arms=True,
        scope='Closed alternative controlled microstudy with generated plans; not complete-task success, calibrated population eta, or publication novelty.',
        local_matrix_truth_not_supplied_to_actor=True,
        provider_USD=None,cost_scope='Local exposed actor API calls are not assumed free; input/output tokens and latency recorded. Common artifacts are physically reused across controls.',
        failures=[dict(name=r['name'],error=r['error']) for r in results if 'error' in r])
    save(OUT/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if OUT.exists():
        raise RuntimeError('Preserve once attempted study and outputs')
    OUT.mkdir()
    specs=specifications()
    registration=dict(at=stamp(),phase='registered_before_actor_or_fixture_execution',situations=specs,
        prior_design=str(ROOT/'artifacts/active_probe_experiment_design_round40_20261012.json'),
        protocol='One shared generated two-plan proposal per situation; both states and three selection feedback controls fixed before any outcomes. Same-state local action matrix executes after all selections.',
        arms=ARMS,actor_output_caps=dict(proposal=2048,selection=192),actor_temperature=dict(proposal=1.,selection=0.),
        expected_actor_calls=42,max_output_tokens=19200,selection_seed_shared_across_arms=True,
        all_cases_run_unprivileged=True,process_uid=UID,VM_calls=0,Fable_calls=0,
        primary='Actual selected local public-contract success targeted-minus-feedback-withheld and targeted-minus-general, all12states reported.',
        secondary='Prediction agreement, actual state separation, pool coverage and action sensitivity; no calibrated likelihood or long-horizon Q claim.',
        fitting=0,explicit_goal_requires_later_full_task_validation=True)
    save(OUT/'registration.json',registration)
    frozen=OUT/'frozen_source';frozen.mkdir()
    for source in [Path(__file__),ROOT/'power_agent/active_probe.py']:
        shutil.copyfile(source,frozen/source.name)
    if not args.run:
        print(json.dumps(dict(registered=True,executed=False,output=str(OUT))));return
    state=dict(pid=os.getpid(),phase='waiting_shared_actor_capacity',at=stamp());save(OUT/'run_status.json',state)
    claims=[]
    try:
        for endpoint in ENDPOINTS:
            claim=None
            while claim is None:
                claim=acquire(endpoint,2,'active-probe-round41','controlled-probe-study')
                if claim is None:
                    time.sleep(5)
            claims.append(claim)
        state.update(phase='running_fixed_six',claims=claims);save(OUT/'run_status.json',state)
        with ThreadPoolExecutor(max_workers=2) as executor:
            results=list(executor.map(lambda pair:case(*pair),[(spec,index) for index,spec in enumerate(specs)]))
        summarize(results)
    finally:
        for claim in claims:
            release(claim['token'],'controlled_study_terminal')
    state.update(phase='completed_fixed_six',finished_at=stamp());save(OUT/'run_status.json',state)


if __name__=='__main__':
    main()
