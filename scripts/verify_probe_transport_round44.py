"""Actual persistent Bash state and invisible outcome receipt, no model/VM calls."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import tempfile

from power_agent.probe_transport import frame,unpack,read_and_remove


class Shell:
    def __init__(self):
        self.child=subprocess.Popen(['bash','--noprofile','--norc'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        self.serial=0
    def execute(self,command):
        self.serial+=1;marker=f'LOCAL_PROBE_RECEIPT_END_{self.serial}'
        self.child.stdin.write(command+'\nprintf '+repr('\n'+marker+'\n')+'\n');self.child.stdin.flush();lines=[]
        while True:
            line=self.child.stdout.readline()
            if line.rstrip('\n')==marker:return ''.join(lines)
            if not line:raise RuntimeError('Actual local shell ended unexpectedly')
            lines.append(line)
    def close(self):
        self.child.stdin.write('exit\n');self.child.stdin.flush();self.child.wait(timeout=2)


def main():
    shell=Shell();checks=[]
    try:
        with tempfile.TemporaryDirectory(prefix='probe44-')as temporary:
            shell.execute('cd '+repr(temporary)+"; export PA_PROBE_ENV_VALUE='unique-real-shell-value'")
            for command,expected,exit_code in [
                ('printf %s "$PA_PROBE_ENV_VALUE"','unique-real-shell-value',0),
                ('printf %s "$PWD"',temporary,0),
                ('does_not_exist_for_probe | cat',None,127),
                ('printf first; printf second >&2; exit 1','firstsecond',1)]:
                packet=frame(command)
                visible=shell.execute(packet['keystrokes'])
                receipt=subprocess.run(['bash','-c',read_and_remove(packet)],capture_output=True,text=True,check=True)
                result=unpack(receipt.stdout,packet)
                assert result['exit_code']==exit_code
                if expected is not None:assert result['output']==expected
                assert result['output'] not in visible
                assert packet['done_marker'] in visible and packet['status_marker'] not in visible
                assert not Path(packet['receipt_path']).exists()
                checks.append(dict(command=command,passed=True,status=exit_code,probe_result_absent_from_terminal=True,temporary_receipt_removed=True))
            assert shell.execute('printf %s "$PA_PROBE_ENV_VALUE"').strip()=='unique-real-shell-value'
    finally:shell.close()
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,cases=checks,export_and_cwd_preserved=True,
        main_shell_state_preserved=True,actor_API_calls=0,VM_calls=0,
        actual_tmux_remote_transport_tested=False,
        scope='Receipt framing in an actual persistent local Bash. Foreground-state remote inspection and tmux polling still require integration verification. Not a task-quality result.')
    path=Path('/cpfs01/pnx/power_agent/artifacts/probe_transport_verification_round44_20261012.json')
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
