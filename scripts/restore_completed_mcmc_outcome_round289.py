"""Recover an existing official score after registry release interrupted final write."""
from datetime import datetime
import json
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');TAG='qwen35_two_methods_seven_hosts_round285_20261018'
name='tb21-native_screen_feedback_recipe-mcmc-sampling-stan-'+TAG
D=ROOT/'artifacts'/('tb21_trials_'+TAG)/name

def main():
    path=D/'outcome.json';old=json.loads(path.read_text());assert old['phase']=='admitted'
    result=json.loads((D/'result.json').read_text());assert result['exception_info'] is None
    reward=result['verifier_result']['rewards']['reward'];assert reward in [0,1]
    assert float((D/'verifier/reward.txt').read_text().strip())==reward
    assert (D/'verifier/test-stdout.txt').is_file()
    log=(D/'trial.log').read_text();assert '[agentbay] session deleted' in log
    errors=(ROOT/'logs'/(name+'.log')).read_text();assert 'release(claim' in errors and 'JSONDecodeError' in errors
    resources=[json.loads(l) for l in (D/'resource-readback.jsonl').open()];assert len({r['container'] for r in resources})>=3 and all(r['passed'] for r in resources)
    requests=[json.loads(l) for l in (D/'native_screen_recipe_requests_round215.jsonl').open()]
    rpc=[json.loads(l) for l in (D/'physical-rpc.jsonl').open()]
    stats=dict(requests=len(requests),responses=len(rpc),valid_output_responses=sum(type(r['usage'].get('completion_tokens')) is int for r in rpc),
        known_output_tokens=sum(r['usage'].get('completion_tokens',0) for r in rpc),known_input_tokens=sum(r['usage'].get('prompt_tokens',0) for r in rpc))
    charge=result['agent_result']['metadata']['full_action_semantic_round84']['all_generation_charged']
    assert stats['requests']==stats['responses']==stats['valid_output_responses'] and charge==stats['known_output_tokens']
    backup=D/'outcome.admitted_before_registry_recovery_round289.json';assert not backup.exists();backup.write_bytes(path.read_bytes())
    seconds=(datetime.fromisoformat(result['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(old['started_at'])).total_seconds()
    recovered=dict(old,phase='terminal',finished_at=result['finished_at'],seconds=seconds,seconds_reconstructed_from_utc=True,
        actual_resources_verified=True,actual_resource_records=resources,endpoint=requests and result['config']['agent']['kwargs']['api_base'],
        provider_USD=None,raw_reward=reward,observed_success=int(reward==1),original_exception=None,cleanup_complete=True,
        physical_RPC=stats,output_charge=charge,output_charge_verified=True,actor_metadata=result['agent_result'],
        original_official_verifier=True,verifier_stdout_present=True,
        recovery_note='Official grading, resource checks and cleanup already completed. Registry JSON error during release prevented outcome final write. Reconstructed from original result, verifier files, physical requests and resource logs; no new generation, no regrading.')
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(recovered,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)
    evidence=dict(task='mcmc-sampling-stan',arm=old['arm'],reward=reward,outcome=str(path),backup=str(backup),cost=stats,
        new_model_calls=0,new_verifier_calls=0,reason=recovered['recovery_note'])
    (ROOT/'artifacts/qwen35_missing_scores_refill_round289_20261018/completed_outcome_recovered.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence))
if __name__=='__main__':main()
