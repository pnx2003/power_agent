"""Run a diagnostic inside a persistent shell without printing its result there."""
import re
import shlex
import uuid


def frame(command, timeout_seconds=2):
    nonce=uuid.uuid4().hex
    path='/tmp/power-agent-probe-'+nonce
    status='__PROBE_STATUS_'+nonce+'__'
    done='__PROBE_DONE_'+nonce+'__'
    # The subshell inherits actual exported environment and cwd, while keeping
    # its instrumentation variables and umask out of the caller's shell state.
    wrapper='( umask 077; timeout --signal=TERM --kill-after=1s '+str(timeout_seconds)+'s bash -o pipefail -c '+shlex.quote(command)+' > '+shlex.quote(path)+' 2>&1; pa_probe_transport_status=$?; printf '+shlex.quote('\n'+status+':%s\n')+' "$pa_probe_transport_status" >> '+shlex.quote(path)+'; printf '+shlex.quote(done+'\n')+'; )\n'
    return dict(command=command,keystrokes=wrapper,receipt_path=path,status_marker=status,done_marker=done)


def unpack(receipt, packet):
    match=re.search(r'\n'+re.escape(packet['status_marker'])+r':(\d+)\r?\n?$',receipt)
    if match is None:
        raise ValueError('Diagnostic has no final completed-status receipt')
    return dict(output=receipt[:match.start()],exit_code=int(match.group(1)))


def read_and_remove(packet):
    path=shlex.quote(packet['receipt_path'])
    return 'cat -- '+path+'; pa_probe_receipt_read_status=$?; rm -f -- '+path+'; exit "$pa_probe_receipt_read_status"'


async def execute(owner,session,command,command_factory):
    """Caller still decides whether/how to reveal the returned receipt to actor."""
    environment=session.environment
    user=owner._environment.default_user
    state=await environment.exec('tmux display-message -p -t '+shlex.quote(owner.name())+' '+shlex.quote('#{pane_current_command}'),user=user,timeout_sec=10)
    if state.return_code!=0 or state.stdout.strip() not in ('bash','sh','zsh'):
        return dict(completed=False,reason='foreground_shell_unavailable',probe_executed=False)
    packet=frame(command)
    timeout,visible=await owner._execute_turn_commands([command_factory(packet['keystrokes'],4.)],session)
    receipt=await environment.exec(read_and_remove(packet),user=user,timeout_sec=10)
    if receipt.return_code!=0:
        return dict(completed=False,reason='receipt_unavailable',probe_executed=True,native_timeout=timeout)
    try:
        parsed=unpack(receipt.stdout,packet)
    except ValueError:
        return dict(completed=False,reason='probe_not_completed',probe_executed=True,native_timeout=timeout)
    return dict(completed=True,probe_executed=True,native_timeout=timeout,
        visible_terminal_output=visible,transport='persistent_shell_private_receipt',**parsed)
