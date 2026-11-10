"""Download author baseline implementations; do not copy local environments or credentials."""
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]/'third_party/paper_baselines_round400'
SOURCES={
    'Sentry':'https://github.com/nuglifeleoji/Sentry.git',
    'GWA':'https://github.com/giansha/Global-Workspace-Agents.git',
    'sentinel':'https://github.com/sunnydubey1111/agent-trajectory-sentinel.git',
}

def main():
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,url in SOURCES.items():
        destination=ROOT/name
        if destination.exists():
            print(f'{name}: existing checkout retained')
            continue
        subprocess.run(['git','clone',url,str(destination)],env=env,check=True)

if __name__=='__main__':main()
