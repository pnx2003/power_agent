import json
import math

from scripts.audit_code_recipe_round158 import main


def test_schedule_replay_distinguishes_parser_feedback_from_real_tool_errors(tmp_path):
    directory = tmp_path/'trial'
    (directory/'agent').mkdir(parents=True)
    def lines(path, values):
        path.write_text(''.join(json.dumps(v)+'\n' for v in values))
    parser_error = 'Previous response had parsing errors:\nERROR: Assistant response stopped without an executable action (length). No commands were executed.'
    samples = []
    wire = []
    top = [[math.log(.6),10,None],[math.log(.36),11,None],[math.log(.04),12,None]]
    for i, (temperature,presence) in enumerate([(.6,0.),(.6,0.),(1.,1.5)]):
        lp = math.log(.6/.96)
        samples.append(dict(event='sample',sample_id=i+1,completion_token_ids=[10],
            proposal_logprobs=[lp],base_logprobs=[lp],
            observation=parser_error if i==0 else 'New Terminal Output:\nValueError: real tool failure\n',
            terminal_output='' if i==0 else 'New Terminal Output:\nValueError: real tool failure\n'))
        wire.append(dict(serial=i+1,scalar_input=True,require_reasoning=True,action_schema=None,top_logprobs_num=64,
            sampling_params=dict(temperature=temperature,presence_penalty=presence,top_p=.95,top_k=20,
                                 min_p=0.,repetition_penalty=1.,sampling_seed=None),
            usage=dict(output_token_logprobs=[[math.log(.6),10,None]],output_top_logprobs=[top])))
    outcome = directory/'outcome.json'
    outcome.write_text(json.dumps(dict(phase='terminal',physical_RPC=dict(requests=3,responses=3))))
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(rows=[dict(task='saved-case',arm='feedback_recipe',outcome=str(outcome))])))
    lines(directory/'physical-rpc.jsonl',wire)
    lines(directory/'agent/cumulative_mcmc_events.jsonl',samples)
    lines(directory/'agent/code_recipe_steps_round157.jsonl',[{}]*3)
    result = main(manifest,dict(complete=True,comparison={}),tmp_path/'audit.json')
    assert result['all_checked_consistent'] and result['records'][0]['returned_recovery_calls']==1
