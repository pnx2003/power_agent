"""Reuse the existing second-seed Qwen3.5 guides for three hard-rule repeats."""
import json
import os
from pathlib import Path
import signal
from datetime import datetime,timezone

from harbor.models.job.config import JobConfig
from scripts.queue_hard_guided_pairwise_pilot import SOURCE
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

ADDITION=ROOT/'artifacts/research_hard_guided_qwen35_replication_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    m=json.loads(MANIFEST.read_text());cells=[]
    for task in ['query-optimize','financial-document-processor','nginx-request-logging']:
        guides=[c for c in m['cells'] if c['host']==161 and c['task']==task and c['arm']=='guide']
        guide=max(guides,key=lambda c:c['seed'])
        template=next(c for c in m['cells'] if c['host']==161 and c['task']==task and c['arm']=='guided_pair_hard')
        assert guide['seed']!=template['seed'] and guide['model_name']==template['model_name']
        cfg=json.loads(Path(template['config']).read_text())
        name=f'research-v11-guided_pair_hard-{task}-seed{guide["seed"]}-remote161-20261011'
        cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
        cfg['agents'][0]['kwargs']['sampling_seed']=guide['seed']
        JobConfig.model_validate(cfg)
        path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell={k:template[k] for k in ['host','task','arm','agent_timeout_sec','model_name','transport_revision','decision_rule','reference_policy','proposal_policy','density_correction_cancelled','scoring_inputs_recorded']}
        cell.update(seed=guide['seed'],config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
            source_snapshot=str(SOURCE),status='prepared',pid=None,matched_guide_job=guide['job'],
            evaluation_cohort='qwen35_second_seed_replication',replication='second_existing_guide_seed')
        cells.append(cell)
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text());current['cells']=cells+current['cells']
    current.update(total_trials=len(current['cells']),hard_guided_qwen35_replication_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),new_actor_trials=3,cells=cells,
        source_snapshot=str(SOURCE),no_new_guide_or_base=True,selection_uses_reward=False,
        selection='All three Qwen3.5 pilot tasks with their already existing second guide seed; no outcome-based task or seed filtering.',
        reason='Use idle Qwen3.5 capacity and obtain replication beyond one seed while reusing existing controls. '
            'The three first-seed hard trials plus these three keep available independent trials in flight; max host slots remains eight.',
        interpretation='Repeated developer tasks, not independent-task or held-out confirmation. '
            'Second-seed guide comparison is matched in model/host/task/seed and nominal budgets; no same-seed guided-neutral rerun.')
    ADDITION.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=3,design_slots=current['total_trials'])))


if __name__=='__main__':main()
