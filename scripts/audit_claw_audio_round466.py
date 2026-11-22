"""Audit saved audio runs, public scenario identity, and shared service failures."""
import collections
import datetime
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from power_agent.clawarena_scenario_round466 import scenario_ids,identify_scenario
R=ROOT/'artifacts'
OUT=R/'claw_audio_audit_round466_20261101'


def read(path):return json.loads(path.read_text())


def one(folder,errors):
    job=read(folder/'job.json');report=read(folder/'report.json')
    scenarios=report['scenarios'];intervals=[];notifications=[];identity_checks=[]
    allowed=scenario_ids(read(folder/'inventory.json'),job)
    for path in (folder/'runs').glob('*/*/sessions/main.jsonl'):
        scenario=path.parents[1].name;timestamps=[];round_number=0;first_checked=False
        for line in path.open():
            record=json.loads(line);stamp=record.get('timestamp')
            if isinstance(stamp,(float,int)):timestamps.append(stamp)
            if record.get('is_real_user_question'):round_number+=1
            if record.get('role')=='user' and not first_checked:
                messages=[dict(role='user',content=str(record.get('content',''))+'\n'+
                    '\n'.join(record.get('system_reminders',[])))]
                observed=identify_scenario(messages,allowed)
                identity_checks.append(dict(scenario=scenario,identified=observed,passed=observed==scenario))
                first_checked=True
            text=str(record.get('content',''))
            if '500 Internal Server Error' in text and '18902' in text:
                notifications.append(dict(scenario=scenario,question_ordinal=round_number,timestamp=stamp))
        if timestamps:intervals.append((min(timestamps),max(timestamps)))
    overlap=[e for e in errors if any(a<=e['at']<=b for a,b in intervals)]
    stages=collections.Counter();kinds=collections.Counter();tags=collections.Counter()
    for line in (folder/'sampling_stages.jsonl').open():
        record=json.loads(line)
        if record.get('role')!='main':continue
        tags[str(record.get('scenario'))]+=1
        plan=record.get('progress_plan',{});state=plan.get('state',{})
        stages['manager_replies']+=1;stages['recovery_active']+=bool(state.get('active'))
        stages['fresh_error']+=bool(plan.get('observed_new_public_cycle') and state.get('public_error'))
        stages['fresh_repeat']+=bool(plan.get('observed_new_public_cycle') and state.get('repeated_action_output'))
        kinds[str(state.get('active_error_kind'))]+=1
    return dict(folder=str(folder),policy=job['policy'],seed=job['seed'],
        scenarios=len(scenarios),passed=sum(s['rounds_passed'] for s in scenarios),
        rounds=sum(s['rounds_total'] for s in scenarios),recipe=job.get('progress_profile'),
        old_request_scenario_tags=dict(tags),scenario_fix_replay=identity_checks,
        observed_gemma_failure_notifications=notifications,
        scenarios_with_observed_gemma_failure=len({x['scenario'] for x in notifications}),
        shared_service_errors_during_active_windows=dict(collections.Counter(x['type'] for x in overlap)),
        shared_error_attribution='These are shared service counts during this arm’s active windows, not this arm’s own request counts.',
        manager_sampling=dict(stages),active_error_kind=dict(kinds))


def main():
    errors=[json.loads(line) for line in (R/'gemma_audio_round421_20261030/errors.jsonl').open()]
    groups={}
    for label,role,policy in [('base111','147','fixed_base'),('main111','168','ablate_error_types')]:
        groups[label]=[
            R/f'gemma_audio_round421_20261030/campaign/jobs/clawarena_{policy}_s111',
            R/f'mixed_audio_round422_20261030/{role}/audio_campaign/jobs/clawarena_{policy}_s111']
    for policy in ['fixed_base_s777','main_claw404_s777','ablate_claw_no_loop404_s111',
                   'ablate_claw_temperature_only404_s111','ablate_claw_presence_only404_s111',
                   'ablate_claw_no_adaptive404_s111','ablate_claw_no_error_trigger404_s111']:
        groups[policy]=[R/'completion_rebalance_round433_20261031/audio_campaign/jobs'/('clawarena_'+policy)]
    rows=[]
    for label,folders in groups.items():
        parts=[one(folder,errors) for folder in folders]
        rows.append(dict(label=label,passed=sum(p['passed'] for p in parts),rounds=sum(p['rounds'] for p in parts),
            scenarios=sum(p['scenarios'] for p in parts),parts=parts))
    result=dict(at=time.time(),groups=rows,
        total_shared_audio_service_errors=dict(collections.Counter(e['type'] for e in errors)),
        confirmed_issues=[
            'Audio jobs copied a 19 non-audio inventory. Every audited audio manager request had scenario=None.',
            'Native per-scenario seed counters therefore collapsed into a shared (None,role) stream; concurrency affects nominal same-seed pairing.',
            'Shared Gemma service had real CUDA out-of-memory failures. Public manager transcripts contain failed Gemma HTTP500 notifications.',
            'Different groups ran under different shared-service error exposure; mere full question coverage does not establish infrastructure-clean comparison.'
        ],
        limitations=[
            'Invalid generated JSON and unsupported modality calls require separate model/adapter attribution; they are not all classified as infrastructure faults.',
            'Recovery activation after a failed audio tool is real observed behavior; changing its policy would be a method variant, not this infrastructure repair.',
            'These findings do not prove that repairing infrastructure will make the main method beat its ablations.'
        ],
        repairs=dict(scenario_identity='Use current public job tasks, not stale inventory, patched in runner sources.',
                     tests='2 passed plus replay against real saved initial user/environment messages.',
                     old_results='Retained without modifying rewards or selecting higher-scoring repeats.'),
        rerun_requirement='Use a healthy fixed audio endpoint and the same corrected scenario mapping for base, main, and all five Qwen3.5 components; new run directories, both seeds kept separately. Do not expand Qwen3.6 or GLM component ablations.')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for row in rows:
        print(row['label'],row['passed'],row['rounds'],'Gemma-failure scenes',
              sum(p['scenarios_with_observed_gemma_failure'] for p in row['parts']),
              'scenario fix checks',sum(len(p['scenario_fix_replay']) for p in row['parts']))


if __name__=='__main__':main()
