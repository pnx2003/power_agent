"""Check reconstructed historical prompt lengths against actual native RPCs."""
import json
from pathlib import Path
import sys
import tomllib

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from tokenizers import Tokenizer
from power_agent.full_context_value_round143 import review_context

def main():
    directory=ROOT/'artifacts/full_context_value_fidelity_round143_20261016'
    protocol=json.loads((directory/'protocol.json').read_text())
    requests={row['candidate_id']:row['payload']['input_ids'][0] for l in (directory/'physical-rpc.jsonl').open() if (row:=json.loads(l))['event']=='request'}
    tokenizer=Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json');records=[]
    for case in protocol['cases']:
        if not case['eligible']:continue
        root=Path(case['source_outcome']).parent;event=next(e for l in (root/'agent/cumulative_mcmc_events.jsonl').open() if (e:=json.loads(l)).get('event')=='sample' and e['sample_id']==case['sample_id'])
        task=tomllib.loads((Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/case['task']/'task.toml').read_text())
        resources=dict(original_agent_timeout_seconds=task.get('agent',{}).get('timeout_sec'),remaining_wall_seconds=None,
            note='Historical clock at this partial-token position is not logged; do not assume a fresh budget.')
        native_length=len(requests[case['candidate_id']])-len(case['partial_ids'])-len(review_context(tokenizer,[],case['next_token'],resources))
        carried=event['context_budget']['continuation_prefix_tokens'];expected=event['completion_token_ids'][carried:]
        matches=[]
        rpc=root/'physical-rpc.jsonl'
        if rpc.exists():
            for line in rpc.open():
                wire=json.loads(line)
                if not (wire.get('requested_output') or 0)>0:continue
                usage=wire.get('usage') or {};lp=usage.get('output_token_logprobs') or []
                if len(lp)==len(expected) and [r[1] for r in lp]==expected:matches.append(usage['prompt_tokens'])
        records.append(dict(candidate_id=case['candidate_id'],task=case['task'],reconstructed_native_prompt_tokens=native_length,
            carried_response_tokens=carried,matched_native_wire_prompt_tokens=matches,
            prompt_length_matches=all(n==native_length+carried for n in matches) if matches else None))
    result=dict(cases=len(records),wire_verified=sum(r['prompt_length_matches'] is True for r in records),
        mismatches=[r for r in records if r['prompt_length_matches'] is False],not_wire_verifiable=sum(r['prompt_length_matches'] is None for r in records),records=records,
        scope='Matches complete sampled output IDs to actual historical RPC and compares prompt length. Exact historical input bytes were not stored on wire; full text reconstruction also relies on the original commit/render code.')
    (directory/'native_prompt_reconstruction_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['records','scope']},indent=2))

if __name__=='__main__':main()
