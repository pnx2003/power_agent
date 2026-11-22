"""Run a user-authorized Claude Code partner through a private gateway connection."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--prompt-file', required=True)
    parser.add_argument('--resume')
    parser.add_argument('--max-output-tokens', type=int, default=20000)
    parser.add_argument('--max-turns', type=int, default=20)
    parser.add_argument('--tool-scope', choices=('research', 'local', 'none'), default='research')
    args = parser.parse_args()
    connection = json.loads(Path('/root/.config/power-agent-claude/connection.json').read_text())
    env = os.environ.copy()
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        env.pop(key, None)
    for key in list(env):
        if key.startswith(('ANTHROPIC_', 'CLAUDE_')):
            env.pop(key)
    env.update(ANTHROPIC_API_KEY=connection['key'], ANTHROPIC_BASE_URL=connection['url'],
               CLAUDE_CONFIG_DIR='/root/.config/power-agent-claude/state',
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1', API_TIMEOUT_MS='180000',
               CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(args.max_output_tokens),
               CLAUDE_CODE_MAX_TURNS=str(args.max_turns))
    tool_names = {'research': 'Read,Glob,Grep,WebSearch,WebFetch',
                  'local': 'Read,Glob,Grep', 'none': ''}[args.tool_scope]
    command = ['claude', '--bare', '-p', '--model', args.model,
               '--output-format', 'json', '--effort', 'high',
               '--tools', tool_names,
               '--allowedTools', tool_names,
               '--strict-mcp-config', '--setting-sources', '', '--name', args.name]
    if args.resume:
        command += ['--resume', args.resume]
    context = ROOT / 'artifacts/claude_research_context_20261011'
    output = ROOT / 'artifacts' / (args.name + '.json')
    errors = ROOT / 'logs' / (args.name + '.stderr')
    metadata = ROOT / 'artifacts' / (args.name + '_run.json')
    with output.open('w') as stdout, errors.open('w') as stderr:
        child = subprocess.Popen(command, cwd=context, env=env, stdin=subprocess.PIPE,
                                 stdout=stdout, stderr=stderr, text=True)
        record = dict(model_requested=args.model, cli_version='2.1.296',
                      endpoint=connection['url'], pid=child.pid,
                      started_at=datetime.now(timezone.utc).isoformat(),
                      output=str(output), status='running', tools_read_only=True)
        record.update(max_output_tokens_per_request=args.max_output_tokens,
                      max_turns=args.max_turns, tool_scope=args.tool_scope)
        metadata.write_text(json.dumps(record, indent=2))
        child.communicate(Path(args.prompt_file).read_text())
    record.update(exit_code=child.returncode, status='exited',
                  finished_at=datetime.now(timezone.utc).isoformat())
    metadata.write_text(json.dumps(record, indent=2))
    print(json.dumps(record))


if __name__ == '__main__':
    main()
