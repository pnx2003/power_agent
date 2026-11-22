"""Independent source/input/numeric readback; no model inference or labels."""
import ast
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from scripts.prepare_boundary4_value_embeddings import segments

ROOT=Path('/cpfs01/pnx/power_agent')
DIRECTORY=ROOT/'artifacts/paired_boundary4_embeddings_round24_20261012'


def main():
    manifest=json.loads((DIRECTORY/'manifest.json').read_text())
    rows=[json.loads(line)for line in(DIRECTORY/'input_features.jsonl').read_text().splitlines()]
    assert manifest['phase']=='complete_no_fit' and len(rows)==manifest['rows']==10
    assert [r['feature_id']for r in rows]==manifest['feature_ids']
    tree=ast.parse((ROOT/'scripts/prepare_boundary4_value_embeddings.py').read_text())
    func=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='segments')
    keys={n.slice.value for n in ast.walk(func)if isinstance(n,ast.Subscript)and
          isinstance(n.slice,ast.Constant)and isinstance(n.slice.value,str)}
    assert keys=={'input_public_history','current_raw_response','publicroot','commands','observation'}
    calls={n.args[0].value for n in ast.walk(func)if isinstance(n,ast.Call)and
           isinstance(n.func,ast.Attribute)and n.func.attr=='get'and n.args and isinstance(n.args[0],ast.Constant)}
    assert calls=={'reasoning_content','content'}
    tokenizer=AutoTokenizer.from_pretrained(manifest['model'],local_files_only=True,padding_side='left')
    audit=[]
    for index,row in enumerate(rows):
        assert row['split']=='training'and row['boundary_action_batches']==4
        branch=Path(row['source_branch_directory']);path=Path(row['source_snapshot_file'])
        assert path==branch/'agent/pre_tool_value_prefixes.jsonl'
        assert (branch.name=='secondary')==(row['branch_role']==1)
        snapshots=[json.loads(line)for line in path.read_text().splitlines()]
        actual=[r for r in snapshots if r['boundary_meaningful_action_batches']==4]
        assert len(actual)==1
        s=actual[0]
        assert s['branch_role']==row['branch_role'] and not s['hidden_verifier_read']
        assert s['original_public_root_prompt']==row['publicroot']
        assert s['input_public_history']==row['input_public_history']
        assert s['current_raw_pre_tool_response']==row['current_raw_response']
        assert s['actual_native_hook_input_prompt']==row['actual_native_hook_input_prompt']
        for key,value in row['selection_time_resources'].items():assert s[key]==value
        assert sum(any(c['keystrokes'].strip()for c in t['commands'])for t in row['input_public_history'])==4
        text=segments(row)
        expected=['Public task and starting prompt:\n'+row['publicroot'],
            '\nCompleted public tool history before this response:\n'+json.dumps([
                dict(commands=t['commands'],observation=t['observation'])for t in row['input_public_history']],ensure_ascii=False),
            '\nCurrent paid assistant response, not yet executed:\n'+json.dumps(dict(
                reasoning_content=row['current_raw_response'].get('reasoning_content'),
                content=row['current_raw_response'].get('content')),ensure_ascii=False)]
        assert text==expected
        tokens=[tokenizer.encode(t,add_special_tokens=False)for t in text]
        lengths=[len(ids)for ids in tokens]
        assert lengths==manifest['segment_raw_token_lengths'][index]
        sequence=tokens[0][:2048]+tokens[1][-4096:]+tokens[2][:2048]
        current_fully_retained=len(tokens[2])<=2048
        assert current_fully_retained and sequence[-len(tokens[2]):]==tokens[2]
        audit.append(dict(feature_id=row['feature_id'],model=row['model'],resource_stratum=row['resource_stratum'],
            group=row['public_instruction_group'],branch_role=row['branch_role'],
            segment_token_lengths=lengths,input_sequence_tokens=len(sequence),
            history_truncated=len(tokens[1])>4096,current_paid_response_fully_retained=True,
            actual_pre_tool_source_fields_equal=True,source_snapshot_file=str(path)))
    values=np.load(DIRECTORY/'embeddings.npy',allow_pickle=False)
    assert list(values.shape)==manifest['shape']==[10,2560]
    assert np.isfinite(values).all()
    norms=np.linalg.norm(values,axis=1)
    assert np.allclose(norms,1,atol=1e-5)
    report=dict(passed=True,input_frozen_rows=10,rows=audit,
        text_allowlist_keys=sorted(keys),raw_response_get_keys=sorted(calls),
        no_current_or_future_tool_observations_added=True,
        complete_current_response_retained_all_rows=True,history_truncations=sum(r['history_truncated']for r in audit),
        shape=list(values.shape),dtype=str(values.dtype),finite=True,
        norm_min=float(norms.min()),norm_max=float(norms.max()),
        manifest_load_seconds=manifest['load_seconds'],manifest_encode_seconds=manifest['embedding_seconds'],
        manifest_peak_gpu_allocated_bytes=manifest['peak_gpu_allocated_bytes'],
        actor_calls=0,API_calls=0,VM_calls=0,encoder_calls=0,tokenizer_only_CPU_reconstruction=True,
        labels_read=False,heldout_read=False,fit_performed=False,frozen_source_or_features_modified=False,
        interpretation='Representation chosen after development outcomes; current branch-local resources are separate recorded numeric inputs. No midpoint-common-budget or one-tail deployment value claim.')
    path=ROOT/'artifacts/boundary4_frozen_embeddings_independent_review_20261012.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(report=str(path),passed=True,shape=report['shape'],history_truncations=report['history_truncations'],encoder_calls=0)))


if __name__=='__main__':main()
