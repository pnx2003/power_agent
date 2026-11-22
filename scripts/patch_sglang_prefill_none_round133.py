"""Apply only the optional-token-list prefill fix; restart the server separately."""
import argparse
from pathlib import Path


def patch_source(source):
    start=source.index('def get_token_ids_logprobs_raw(')
    end=source.index('\ndef ',start+4)
    function=source[start:end]
    prefill=function.index('else:  # prefill')
    if 'if token_ids is None:' in function[prefill:]:return source
    marker='                continue\n'
    insertion=function.index(marker,prefill)+len(marker)
    guard=('            if token_ids is None:\n'
        '                vals.append([])\n'
        '                idxs.append([])\n'
        '                pt += pruned_len\n'
        '                continue\n')
    return source[:start]+function[:insertion]+guard+function[insertion:]+source[end:]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('path',type=Path)
    path=parser.parse_args().path;original=path.read_text();fixed=patch_source(original)
    if fixed==original:print('Already handles None in prefill');return
    backup=path.with_suffix(path.suffix+'.before_round133')
    if not backup.exists():backup.write_text(original)
    path.write_text(fixed)
    print(f'Patched {path}; original at {backup}. Running processes are unchanged until restart.')

if __name__=='__main__':main()
