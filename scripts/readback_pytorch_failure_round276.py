"""Completed PyTorch contract failure and public action features only."""
from datetime import datetime,timezone
import json
from pathlib import Path
import re

ART=Path('/cpfs01/pnx/power_agent/artifacts')
TAG='qwen35_singleton_length_screen_round269_20261017'


def main():
    manifest=json.loads((ART/f'tb21_manifest_{TAG}.json').read_text());records=[]
    for row in manifest['rows']:
        if row['task']!='pytorch-model-recovery':continue
        directory=Path(row['outcome']).parent;outcome=json.loads(Path(row['outcome']).read_text())
        assert outcome['phase']=='terminal'
        tests=json.loads((directory/'verifier/ctrf.json').read_text())['results']['tests']
        stdout=(directory/'verifier/test-stdout.txt').read_text()
        failure=[line.strip() for line in stdout.splitlines() if re.match(r'^E\s',line)]
        samples=[]
        with (directory/'agent/cumulative_mcmc_events.jsonl').open() as stream:
            for line in stream:
                event=json.loads(line)
                if event.get('event')=='sample':samples.append(event)
        declarations=[];scripting=[];parsed=[];errors=0;command_count=0
        for sample in samples:
            try:action=json.loads(sample['response'])
            except json.JSONDecodeError:errors+=1;continue
            parsed.append(action)
            for command in action.get('commands',[]):
                command_count+=1;text=command['keystrokes']
                for line in text.splitlines():
                    if re.search(r'\bdef forward\(',line):declarations.append(line.strip()[:220])
                    if re.search(r'torch\.jit\.(trace|script)\(',line):scripting.append(line.strip()[:220])
        native=0
        p=directory/'phase_recipe_requests_round190.jsonl'
        if p.exists():
            native=sum(json.loads(line)['payload']['sampling_params']['top_k']==-1 for line in p.open())
        records.append(dict(arm=row['arm'],raw_reward=outcome['raw_reward'],
            original_exception_type=(outcome.get('original_exception') or {}).get('exception_type'),
            original_tests=[dict(name=t['name'],status=t['status']) for t in tests],
            original_failure_lines=failure[-5:],public_sample_count=len(samples),public_commands=command_count,
            public_response_json_errors=errors,final_public_task_complete=parsed[-1].get('task_complete') if parsed else None,
            declaration_lines_in_public_commands=list(dict.fromkeys(declarations)),
            jit_call_lines_in_public_commands=list(dict.fromkeys(scripting)),
            actual_hybrid_Native_requests=native if p.exists() else None,
            physical_RPC=outcome['physical_RPC'],cleanup_complete=outcome['cleanup_complete'],
            source_verifier=str(directory/'verifier/test-stdout.txt')))
    result=dict(at=datetime.now(timezone.utc).isoformat(),records=records,new_model_calls=0,new_environment_calls=0,
        task_gain_proven=False,live_policy_changed=False,
        scope='Original terminal verifier contract diagnostics and literal public action features, allfourarms. '
              'No grader rerun or actor feedback. Declarations in commands include intermediate versions and '
              'are not claimed as final saved code. Final verifier forward schema is authoritative for the '
              'observed failed call. No causal attribution to an inactive Native stage.')
    (ART/'pytorch_completed_failure_round276_20261017.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({**result,'records':[{k:v for k,v in r.items() if k not in
        ['declaration_lines_in_public_commands','jit_call_lines_in_public_commands']} for r in records]}))


if __name__=='__main__':main()
