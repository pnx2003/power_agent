"""Real subprocess regressions for inherited pipe hangs in the Claw Bash tool."""
import asyncio
import os
import shlex
import signal
import sys
from pathlib import Path

from clawarena_team.tools.basic import BashTool


def test_timeout_reaps_pipeline_without_hanging(tmp_path):
    async def exercise():
        tool = BashTool()
        pidfile = tmp_path / 'child.pid'
        command = f'sleep 30 & echo $! > {shlex.quote(str(pidfile))}; wait'
        try:
            result = await asyncio.wait_for(tool._run_command(command, str(tmp_path), .2, 4096), 3)
            assert result == (None, 'bash timeout after 200ms')
            child = int(pidfile.read_text())
            stat = Path(f'/proc/{child}/stat')
            assert not stat.exists() or stat.read_text().split()[2] == 'Z'
        finally:
            if pidfile.exists():
                try: os.kill(int(pidfile.read_text()), signal.SIGKILL)
                except ProcessLookupError: pass
    asyncio.run(exercise())


def test_cancel_cleans_command_descendants(tmp_path):
    async def exercise():
        tool = BashTool()
        pidfile = tmp_path / 'child.pid'
        command = f'sleep 30 & echo $! > {shlex.quote(str(pidfile))}; wait'
        task = asyncio.create_task(tool._run_command(command, str(tmp_path), 60, 4096))
        try:
            for _ in range(100):
                if pidfile.exists(): break
                await asyncio.sleep(.01)
            assert pidfile.exists()
            task.cancel()
            try: await asyncio.wait_for(task, 3)
            except asyncio.CancelledError: pass
            else: raise AssertionError('Cancellation must propagate')
            stat = Path(f'/proc/{int(pidfile.read_text())}/stat')
            assert not stat.exists() or stat.read_text().split()[2] == 'Z'
        finally:
            if pidfile.exists():
                try: os.kill(int(pidfile.read_text()), signal.SIGKILL)
                except ProcessLookupError: pass
    asyncio.run(exercise())


def test_success_retains_exit_and_output(tmp_path):
    result = asyncio.run(BashTool()._run_command('printf result; printf issue >&2; exit 7', str(tmp_path), 2, 4096))
    assert result == (7, 'exit=7\n--- stdout ---\nresult\n--- stderr ---\nissue')
