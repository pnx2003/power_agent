"""Terminal recovery that keeps the current container and its files."""

import asyncio
import re
import shlex

from harbor.agents.terminus_2.tmux_session import TmuxSession

CONTROL_KEY = r'C-[a-z\[\]\\^_?@]|Escape'


def normalize_control_keys(keys):
    """Interpret leading control-key lines, leaving script bodies literal."""
    normalized = []
    for key in [keys] if isinstance(keys, str) else keys:
        while match := re.match(r'^(' + CONTROL_KEY + r')(?:\r?\n|$)', key):
            normalized.append(match[1])
            key = key[match.end():]
        if key:
            normalized.append(key)
    return normalized


class ArtifactTmuxSession(TmuxSession):
    def __init__(self, *args, cwd='/app', on_recovery=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_cwd = cwd
        self._on_recovery = on_recovery
        self._recovery_notice = ''
        self._tmux_prefix_pending = False

    def _prepare_keys(self, keys, block):
        return super()._prepare_keys(normalize_control_keys(keys), block)

    async def _send_keys_to_session(self, keys, action):
        keys = list(keys)
        # send-keys goes straight to the PTY, bypassing tmux's client key
        # bindings. Implement the explicitly requested new-window shortcut
        # here so a raw-mode console cannot trap the Agent in the guest.
        if keys and re.fullmatch(r'C-b\s*c\s*', keys[0]):
            keys[:1] = ['C-b', 'c']
        if self._tmux_prefix_pending:
            keys.insert(0, 'C-b')
            self._tmux_prefix_pending = False
        if keys == ['C-b']:
            self._tmux_prefix_pending = True
            return
        if len(keys) >= 2 and keys[0] == 'C-b' and keys[1].strip() == 'c':
            result = await self.environment.exec(
                f'tmux new-window -t {shlex.quote(self._session_name)} '
                f'-c {shlex.quote(self._last_cwd)} '
                + shlex.quote('bash --noprofile --norc'), user=self._user, timeout_sec=30)
            if result.return_code:
                raise RuntimeError(f'Could not open host shell: {result.stderr}')
            self._previous_buffer = None
            self._recovery_notice += (
                'Opened a new host-shell window in the same container at your request. '
                'The previous console and all its processes remain alive. '
                'Use this shell to inspect or close diagnostic clients without stopping '
                'the service they connect to.\n')
            keys = keys[2:]
        sent_control = False
        while keys and re.fullmatch(CONTROL_KEY, keys[0]):
            sent_control = True
            await super()._send_keys_to_session([keys.pop(0)], action)
            # SIGINT flushes the tty input queue. Sending the next command in
            # the same tmux message can discard it together with interrupted input.
            if keys:
                await asyncio.sleep(0.2)
        if keys:
            if sent_control:
                await self.ensure_live()
            await super()._send_keys_to_session(keys, action)

    async def _keep_dead_pane(self):
        result = await self.environment.exec(
            f'tmux set-option -w -t {shlex.quote(self._session_name)} remain-on-exit on',
            user=self._user, timeout_sec=30)
        if result.return_code:
            raise RuntimeError(f'Could not preserve terminal pane: {result.stderr}')

    async def start(self):
        await super().start()
        await self._keep_dead_pane()
        self._recovery_notice += (
            'Terminal controls: C-] and C-\\ are supported as control keys. '
            'To leave a raw console without stopping its service, send C-b then c '
            'to open a new host-shell window in this container. Close temporary '
            'diagnostic connections before marking a service task complete.\n')

    async def ensure_live(self):
        target = shlex.quote(self._session_name)
        result = await self.environment.exec(
            f'tmux display-message -p -t {target} '
            + shlex.quote('#{pane_dead}|#{pane_current_path}'),
            user=self._user, timeout_sec=30)
        dead, _, cwd = (result.stdout or '').strip().partition('|')
        if result.return_code == 0 and dead == '0':
            if cwd:
                self._last_cwd = cwd
            return
        if result.return_code == 0 and dead == '1':
            command = f'tmux respawn-pane -t {target} -c {shlex.quote(self._last_cwd)}'
        elif any(marker in (result.stderr or '').lower() for marker in (
                'no server running', 'no sessions', "can't find", 'error connecting',
                'failed to connect')):
            command = self._tmux_start_session
        else:
            raise RuntimeError(f'Could not inspect terminal: {result.stdout} {result.stderr}')
        restarted = await self.environment.exec(command, user=self._user, timeout_sec=30)
        if restarted.return_code:
            raise RuntimeError(f'Could not restart terminal shell: {restarted.stderr}')
        await self._keep_dead_pane()
        await super().send_keys([f'cd -- {shlex.quote(self._last_cwd)}', 'Enter'])
        self._previous_buffer = None
        self._recovery_notice = (
            'The terminal shell exited and was restarted in the same container. '
            'Files were retained; shell-local variables were lost. '
            'No previous task commands were replayed. Inspect the current state before continuing.\n')
        if self._on_recovery:
            self._on_recovery(cwd=self._last_cwd, files_retained=True, commands_replayed=0)

    async def send_keys(self, keys, **kwargs):
        await self.ensure_live()
        return await super().send_keys(keys, **kwargs)

    async def get_incremental_output(self):
        await self.ensure_live()
        output = await super().get_incremental_output()
        notice, self._recovery_notice = self._recovery_notice, ''
        return notice + output
