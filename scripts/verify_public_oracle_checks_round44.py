"""Real compiled rare-case bug and text protocol checks, not handcrafted agent wins."""
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import subprocess
import struct
import tempfile

from power_agent.public_oracle_checks import check


SOURCE='''#include <stdio.h>
#include <stdint.h>
#include <string.h>
int main(void){int32_t n; while(fread(&n,4,1,stdin)==1){uint32_t u;
if(n == -104729){u=PAYLOAD;}else{float v=(float)n*0.125f; memcpy(&u,&v,4);}
fwrite(&u,4,1,stdout);}return 0;}
'''


def main():
    with tempfile.TemporaryDirectory(prefix='public-oracle44-')as temp:
        directory=Path(temp)
        for name,payload in [('oracle','0x7fc00001u'),('good','0x7fc00001u'),('bad','0x7fc00000u')]:
            source=directory/(name+'.c');source.write_text(SOURCE.replace('PAYLOAD',payload))
            subprocess.run(['gcc','-O2',str(source),'-o',str(directory/name)],check=True,capture_output=True)
        config=dict(mode='binary_i32_f32',oracle_argv=[str(directory/'oracle')],candidate_argv=[str(directory/'bad')],
            candidate_path=str(directory/'bad'),seed=2026104401,random_count=256,deadline_seconds=10)
        bad=check(config);assert bad['status']=='violation'
        assert any(x.get('input_int32')==-104729 for x in bad['examples'])
        rng=random.Random(2026104401)
        random_only=[rng.randint(-2147483648,2147483647)for _ in range(256)]
        assert -104729 not in random_only
        stream=b''.join(struct.pack('<i',n)for n in random_only)
        uniform_results=[subprocess.run([str(directory/name)],input=stream,capture_output=True,check=True).stdout for name in ['oracle','bad']]
        assert uniform_results[0]==uniform_results[1] and len(uniform_results[0])==4*256
        config.update(candidate_argv=[str(directory/'good')],candidate_path=str(directory/'good'))
        good=check(config);assert good['status']=='passed_finite_checks'
        oracle=directory/'text_oracle';oracle.write_text('#!/usr/bin/python3\nimport sys\ns=sys.stdin.readline().removesuffix("\\n")\nprint(s[::-1])\n');oracle.chmod(0o755)
        candidate=directory/'text_candidate.py';candidate.write_text('import sys\nprint(sys.stdin.readline().removesuffix("\\n"))\n')
        text_config=dict(mode='text_line',oracle_argv=[str(oracle)],candidate_argv=['python3',str(candidate)],
            candidate_path=str(candidate),seed=2026104401,random_count=16,deadline_seconds=10)
        text_bad=check(text_config);assert text_bad['status']=='violation'
        candidate.write_text('import sys\nprint(sys.stdin.readline().removesuffix("\\n")[::-1],end="")\n')
        text_good=check(text_config);assert text_good['status']=='passed_finite_checks'
        result=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,
            binary_rare_case=bad,binary_correct=good,text_wrong=text_bad,text_correct_no_terminal_newline=text_good,
            random_only_small_batch_missed_rare_case=True,actor_API_calls=0,VM_calls=0,
            scope='Actual independent C executables and Python line programs verify checker behavior. This is not an agent task win or universal branch coverage guarantee.')
    path=Path('/cpfs01/pnx/power_agent/artifacts/public_oracle_checker_verification_round44_20261012.json')
    path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k not in ['binary_rare_case','binary_correct','text_wrong','text_correct_no_terminal_newline']}))


if __name__=='__main__':main()
