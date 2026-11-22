"""Inventory existing base outcomes without selecting on their reward."""
import json
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts.analyze_v68_results import result_metadata
from scripts.analyze_research_trajectories import contract
from scripts.run_research_expanded_boundary import ROOT, TASKS, MANIFEST
from scripts.audit_research_selection import verifier_audit


def main():
    configs=[];rows=[]
    roots=[ROOT/'jobs',Path('/cpfs01/pnx/terminal-bench-2-1/jobs')]
    for root in roots:
        for path in root.glob('*/config.json'):
            config=json.loads(path.read_text()); agents=config.get('agents',[])
            if not agents:continue
            actor=agents[0];kw=actor.get('kwargs',{});model=actor.get('model_name','') or ''
            plain=(actor.get('name')=='terminus-2' and not actor.get('import_path'))
            explicit=kw.get('diagnostic_arm')=='base'
            if not (plain or explicit) or not any(v in model for v in ('Qwen3.5','Qwen3.6')):continue
            params=contract(config)
            configs.append(dict(config=str(path),contract=params))
            for task in TASKS:
                for result in path.parent.glob(task+'__*/result.json'):
                    meta=result_metadata(result)
                    if meta['exception'] is not None or meta['reward'] is None:continue
                    official=tomllib.loads((Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/task/'task.toml').read_text())['agent']['timeout_sec']
                    execution=meta.get('agent_execution') or {}
                    elapsed=None
                    if execution.get('started_at') and execution.get('finished_at'):
                        elapsed=(datetime.fromisoformat(execution['finished_at'].replace('Z','+00:00'))-
                                 datetime.fromisoformat(execution['started_at'].replace('Z','+00:00'))).total_seconds()
                    effective=(actor.get('override_timeout_sec') or official)*config.get('timeout_multiplier',1)
                    rows.append(dict(model=model,task=task,job=str(path.parent),config=str(path),
                        contract=params,result=meta,effective_agent_timeout_sec=effective,
                        verifier_integrity=verifier_audit(meta),
                        official_agent_timeout_sec=official,actor_elapsed_sec=elapsed,
                        public_trajectory=str(result.parent/'agent/trajectory.json'),
                        official_time_posthoc_reward=(meta['reward'] if elapsed<=official else 0) if elapsed is not None else None,
                        within_current_whole_output_cap=meta['n_output_tokens']<=131072))
    m=json.loads(MANIFEST.read_text());selected=[]
    for model in sorted({h.get('model_name') for h in m['hosts'].values() if h.get('model_name')}):
        for task in TASKS:
            candidates=[r for r in rows if r['model']==model and r['task']==task
                        and r['verifier_integrity']['status']=='no_detected_infrastructure_error']
            if not candidates:continue
            # Rank by configuration resemblance, then fixed path. Never use
            # reward, generated output count, or completion speed for selection.
            def rank(r):
                c=r['contract']
                return (c['reply_cap']!=80000,c['temperature']!=1,
                    r['effective_agent_timeout_sec']!=r['official_agent_timeout_sec'],
                    c['whole_returned_cap']!=131072,
                    Path(r['job']).name!='tb-2-1-qwen-full2',r['job'],r['result']['result'])
            chosen=min(candidates,key=rank)
            selected.append(dict(chosen,candidates=len(candidates),
                strict_model_host_seed_budget_match=False,
                interpretation='Reuse existing result as historical reference; '
                    'posthoc time cutoff is descriptive, not a rerun with an official deadline. '
                    'One historical trial is not multiple independent controls.'))
    out=dict(created_at=datetime.now(timezone.utc).isoformat(),configs_scanned=sum(len(list(r.glob('*/config.json'))) for r in roots),
        base_configs=len(configs),eligible_existing_results=len(rows),
        configs=configs,results=rows,selected_references=selected,
        selection_rule='Same model and task; exclude detected verifier infrastructure failures '
            'regardless of reward; prioritize response cap, temperature and official time '
            'contract; deterministic path order. Never select on reward.',
        missing=[dict(model=model,task=task) for model in sorted({h.get('model_name') for h in m['hosts'].values() if h.get('model_name')})
                 for task in TASKS if not any(r['model']==model and r['task']==task for r in selected)])
    target=ROOT/'artifacts/reusable_base_inventory_20261011.json'
    target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(report=str(target),base_configs=len(configs),eligible_results=len(rows),
        selected=[dict(model=r['model'],task=r['task'],job=Path(r['job']).name,reward=r['result']['reward'],
            reply_cap=r['contract']['reply_cap'],effective_agent_timeout_sec=r['effective_agent_timeout_sec'],
            historical_trials=r['candidates']) for r in selected],missing=out['missing'])))


if __name__=='__main__':main()
