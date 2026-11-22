"""Keep a replacement gateway alive only while its original evaluation owner lives."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time

def birth(pid):
    p=Path(f'/proc/{pid}/stat')
    if not p.exists():return None
    fields=p.read_text().rsplit(')',1)[1].split()
    return None if fields[0]=='Z' else fields[19]

def main():
    p=argparse.ArgumentParser();p.add_argument('--owner',type=int,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    original=birth(a.owner)
    if original is None:return
    command=a.command[1:] if a.command and a.command[0]=='--' else a.command
    child=subprocess.Popen(command)
    try:
        while birth(a.owner)==original:
            code=child.poll()
            if code is not None:raise RuntimeError(f'Replacement gateway exited: {code}')
            time.sleep(2)
    finally:
        if child.poll() is None:child.terminate()
        child.wait(timeout=30)

if __name__=='__main__':main()
