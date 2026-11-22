"""Measure historical reasoning lengths and amend only unstarted dynamic candidates."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign
from scripts.run_terminal_research_round335 import build_config,TB_PYTHON
from scripts.register_exploration_first_round340 import VARIANTS

BOUNDARIES={'clawarena':128,'skillsbench':128,'terminalbench':512}
SOURCE=campaign.D/'terminal_source_round341'


def distribution(completed,unclosed):
    values=sorted(completed)
    return dict(completed_thoughts=len(values),unclosed_thoughts=len(unclosed),
        quantiles={str(q):values[int(q*(len(values)-1))] for q in [.5,.75,.9,.95,.99]},
        exposure={str(t):dict(count=sum(v>=t for v in values),fraction=sum(v>=t for v in values)/len(values))
                  for t in [64,128,256,512,1024,2048,4096,8192]},
        unclosed_lower_bounds=unclosed,
        counting='Generated tokens through the natural thought-close marker, including that marker. Unclosed thoughts kept separate; no action tokens counted.')


def thought_length(stages):
    thought=[s for s in stages if s['phase'] in ('short_thought','long_thought','recovery_thought')]
    closed=[s['prefix_reply_tokens']+s['returned_tokens'] for s in thought if s.get('natural_thought_close')]
    return (min(closed),True) if closed else (max((s['prefix_reply_tokens']+s['returned_tokens'] for s in thought),default=0),False)


def measure():
    profiles={}
    for benchmark,path in {
        'clawarena':campaign.D/'jobs/02_clawarena_method_s111/sampling_stages.jsonl',
        'skillsbench':ROOT/'artifacts/skillsbench_method_rerun_round322_20261020/sampling_stages.jsonl',
    }.items():
        completed=[];unclosed=[];tasks=set()
        for line in path.open():
            row=json.loads(line)
            if row.get('arm')!='thought05':continue
            length,closed=thought_length(row['stages'])
            if not length:continue
            (completed if closed else unclosed).append(length);tasks.add(row['scenario'])
        profiles[benchmark]=dict(source=str(path),tasks=len(tasks),**distribution(completed,unclosed))
    analysis=ROOT/'artifacts/tb21_analysis_hybrid_missing_refill_round302_20261018.json'
    completed=[];unclosed=[];tasks=set()
    for row in json.loads(analysis.read_text())['records']:
        if row['arm']!='hybrid_thought05' or not row.get('valid'):continue
        events=Path(row['outcome']).parent/'agent/cumulative_mcmc_events.jsonl'
        if not events.exists():continue
        groups={}
        for line in events.open():
            event=json.loads(line)
            if event.get('event')=='hybrid_sampling_stage':groups.setdefault(event['reply_serial'],[]).append(event)
        for stages in groups.values():
            length,closed=thought_length(stages)
            if length:(completed if closed else unclosed).append(length)
        tasks.add(row['task'])
    profiles['terminalbench']=dict(source=str(analysis),tasks=len(tasks),**distribution(completed,unclosed))
    return profiles


def amend(plan):
    plan=json.loads(json.dumps(plan))
    for job in plan['jobs']:
        if job['policy'] in VARIANTS:
            job['policy_overrides']={'length_boundary':BOUNDARIES[job['benchmark']]}
            job['reasoning_calibration']='round341'
            if job['benchmark']=='terminalbench':job['source_snapshot']=str(SOURCE)
    plan['reasoning_calibration_round341']=dict(at=campaign.now(),boundaries=BOUNDARIES,
        scope='Only the 15 unstarted round340 candidates; original registered method and fixed controls unchanged.',
        rationale='Coarse thresholds near each benchmark historical upper-decile reasoning length. Lengths, not success scores, determine calibration.',
        limitations='Historical policy-dependent, reply-weighted profiles; not a proven optimum or independent validation. TerminalBench has a much longer upper tail.',
        profiles=str(campaign.D/'analysis_round341/reasoning_profiles.json'))
    return plan


def main():
    path=campaign.D/'plan.json';before=json.loads(path.read_text())
    if 'reasoning_calibration_round341' in before:
        print('Already calibrated');return
    status=json.loads((campaign.D/'progress.json').read_text())
    for job in before['jobs']:
        if job['policy'] in VARIANTS and (job['id']==status['job'] or (campaign.D/'jobs'/job['id']/'execution.json').exists()):
            raise RuntimeError('Calibration is restricted to unstarted candidates: '+job['id'])
    profiles=measure();campaign.write(campaign.D/'analysis_round341/reasoning_profiles.json',profiles)
    plan=amend(before)
    if not SOURCE.exists():shutil.copytree(campaign.D/'terminal_source_round340',SOURCE,ignore=shutil.ignore_patterns('__pycache__','*validation*.json'))
    for name in ['power_agent/research_sampling_round326.py','power_agent/tb21_registered_sampling_round335.py',
                 'scripts/run_terminal_research_round335.py']:
        shutil.copyfile(ROOT/name,SOURCE/name)
    templates=json.loads((SOURCE/'templates.json').read_text())
    inputs=[build_config(templates[t],j,t,'http://127.0.0.1:18610/v1','boundary-check',campaign.D/'registration_check')
            for j in plan['jobs'] if j['policy'] in VARIANTS and j['benchmark']=='terminalbench' for t in j['tasks']]
    campaign.write(SOURCE/'reasoning_calibration_validation.json',inputs)
    code="import json;from pathlib import Path;from harbor.models.trial.config import TrialConfig;rows=json.loads(Path("+repr(str(SOURCE/'reasoning_calibration_validation.json'))+").read_text());[TrialConfig.model_validate(r) for r in rows];print('Validated',len(rows),'calibrated configurations')"
    subprocess.run([str(TB_PYTHON),'-c',code],cwd=ROOT,check=True)
    shutil.copyfile(path,campaign.D/'plan_before_round341.json');campaign.write(path,plan)
    for name in ['power_agent/research_sampling_round326.py','scripts/research_sampling_gateway_round326.py',
                 'scripts/clawarena_paired_proxy_round307.py','power_agent/tb21_registered_sampling_round335.py',
                 'scripts/run_terminal_research_round335.py','scripts/calibrate_reasoning_boundaries_round341.py']:
        target=campaign.D/'source_round341'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    print(json.dumps(dict(boundaries=BOUNDARIES,amended_jobs=15,jobs=len(plan['jobs'])),indent=2))


if __name__=='__main__':main()
