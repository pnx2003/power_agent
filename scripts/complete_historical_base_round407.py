"""Complete the five missing original Skills base tasks; never replace valid scores."""
import json,os,subprocess,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/urgent_completion_round407_20261029'
CAMPAIGN=ROOT/'artifacts/main_ablation_round404_20261027/local/campaign'
BASE=ROOT/'artifacts/skillsbench_official_round312_20261019/manifest.json'
FOLDER=CAMPAIGN/'jobs/skillsbench_fixed_base_s111'

if __name__=='__main__':
    tasks=set(json.loads((ROOT/'artifacts/progress_confirmation_round375_20261025/plan.json').read_text())['skills_jobs'][0]['tasks'])
    rows=json.loads(BASE.read_text())['rows']
    missing=[r['task'] for r in rows if r['arm']=='base' and r['task'] in tasks and not r.get('valid')]
    subset=RUN/'historical_base_missing.json';subset.write_text(json.dumps(missing))
    env=dict(os.environ,MAIN404_TASK_SUBSET=str(subset),AGENTBAY_KEY_IDS='9a2e2d,94825e,f16e72',
        AGENTBAY_KEY_SOFT_CAP='64',PAPER_BASELINES_ACTIVE_QUEUE='round402')
    command=[str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',
        str(ROOT/'scripts/run_main_ablation_round404.py'),'--model','Qwen/Qwen3.5-35B-A3B',
        '--run-dir',str(CAMPAIGN),'--benchmark','skillsbench','--policy','fixed_base','--seed','111',
        '--endpoints','http://127.0.0.1:18600',
        '--concurrency','5','--per-endpoint-cap','12','--gateway-port','21220']
    while missing:
        with (RUN/'historical_base.log').open('a') as log:subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=log)
        latest=json.loads(BASE.read_text());fresh=FOLDER/'manifest.json';updates={}
        if fresh.exists():updates={r['task']:r for r in json.loads(fresh.read_text())['rows'] if r.get('valid')}
        imported=[]
        for row in latest['rows']:
            if row['arm']=='base' and not row.get('valid') and row['task'] in updates:
                new=updates[row['task']]
                for k in ['valid','reward','error','test_summary','test_pass_fraction','attempt_directory']:row[k]=new.get(k)
                row.update(phase='terminal',completion_round407=dict(source=str(fresh),seed=111,
                    sampling='original fixed base T0.6, top_p0.95, top_k20, presence0'))
                imported.append(row['task'])
        if imported:
            temporary=BASE.with_suffix('.round407.tmp');temporary.write_text(json.dumps(latest,indent=2));temporary.replace(BASE)
        missing=[r['task'] for r in latest['rows'] if r['arm']=='base' and r['task'] in tasks and not r.get('valid')]
        (RUN/'historical_base_status.json').write_text(json.dumps(dict(at=time.time(),remaining=missing,imported=imported)))
        if missing:time.sleep(60)
