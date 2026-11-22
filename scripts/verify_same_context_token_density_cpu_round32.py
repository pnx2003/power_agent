"""Numeric causal-shift/padding/terminal proof with a CPU fake backbone/head."""
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from scripts.same_context_token_density_core_round32 import numpy_selected_logprobs,predictor_positions,token_array_from_raw_line


def backbone(tokens,mask):
    # Each hidden position depends only on unpadded tokens through that position.
    values=np.cumsum(np.asarray(tokens)*np.asarray(mask))
    count=np.cumsum(mask)
    return np.column_stack([values,count]).astype(np.float64)


def head(states):
    weights=np.array([[.2,-.1,.4,.1,-.3,.2,-.2],[.1,.3,-.2,.4,.1,-.2,.3]])
    return states@weights


def main():
    tokens=[1,2,4,3,6];mask=[1]*len(tokens);positions=[2,3,4]
    hidden=backbone(tokens,mask);values=numpy_selected_logprobs(hidden,head,tokens,positions,mask,chunk=2)
    logits=head(hidden);expected=[]
    for target in positions:
        row=logits[target-1];norm=np.log(np.exp(row-row.max()).sum())+row.max()
        expected.append(float(row[tokens[target]]-norm))
    assert np.allclose(values,expected,rtol=0,atol=1e-12)
    wrong=[]
    for target in positions:
        row=logits[target];wrong.append(float(row[tokens[target]]-(np.log(np.exp(row-row.max()).sum())+row.max())))
    assert not np.allclose(values,wrong)
    padded=[0,0]+tokens;padded_mask=[0,0]+mask
    pad_values=numpy_selected_logprobs(backbone(padded,padded_mask),head,padded,[i+2 for i in positions],padded_mask,chunk=1)
    assert np.allclose(values,pad_values,rtol=0,atol=1e-12)
    altered=tokens[:3]+[5,0]
    first=numpy_selected_logprobs(backbone(altered,mask),head,altered,[2],mask)
    assert np.isclose(first[0],values[0])
    # EOS is an ordinary observed last target, not a request to generate stop.
    assert tokens[positions[-1]]==6 and np.isfinite(values[-1])
    incomplete=[]
    for target,attention in (([0],mask),([len(tokens)],mask),([2],[0,0,1,1,1])):
        try:predictor_positions(target,attention)
        except ValueError:incomplete.append(True)
        else:raise AssertionError('Scoring needs actual causal predecessor, target and nonpadding context')
    raw=json.dumps(dict(prompt_tokens=[1,2],response_tokens=[3,4],reward='DO NOT READ',tool_output='FUTURE GRADER'))
    assert token_array_from_raw_line(raw,'prompt_tokens')==[1,2]
    assert token_array_from_raw_line(raw,'response_tokens')==[3,4]
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,CPU_fake_module_only=True,
        real_model_GPU_API_VM_fit_calls=0,actual_model_class_forward_not_validated=True,
        causal_target_t_uses_hidden_t_minus1=True,max_numeric_error=float(np.max(abs(np.asarray(values)-expected))),
        incorrect_unshifted_logits_rejected=True,left_padding_offset_equivalent=True,
        future_suffix_changes_do_not_change_earlier_probability=True,
        observed_last_EOS_scored=True,unavailable_partial_context_or_padding_not_scored=True,
        outcome_fields_not_parsed_by_token_array_decoder=True,
        no_full_context_vocab_logits_in_real_plan=True,
        scope='CPU algebra/position proof only; actual Qwen3.5 class, normalized inference precision, weights and token dictionary need separate readiness.')
    path=Path('/cpfs01/pnx/power_agent/artifacts/same_context_token_density_CPU_review_round32_20261012.json')
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(artifact=str(path),passed=True,error=report['max_numeric_error'])))


if __name__=='__main__':main()
