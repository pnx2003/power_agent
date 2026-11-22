"""Replicate all three pilot tasks on both new hosts using their existing second guide seed."""
import json
import os
from pathlib import Path
import signal
from datetime import datetime,timezone

from harbor.models.job.config import JobConfig
from scripts.queue_completion_gated_guided_pilot import SOURCE
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

ADDITION=ROOT/'artifacts/research_completion_gate_replications_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    m=json.loads(MANIFEST.read_text());cells=[]
    for host in [153,161]:
        for task in ['query-optimize','financial-document-processor','nginx-request-logging']:
            guide=max((c for c in m['cells'] if c['arm']=='guide' and c['host']==host and c['task']==task),
                key=lambda c:c['seed'])
            template=next(c for c in m['cells'] if c['arm']=='completion_guided_hard' and c['host']==host and c['task']==task)
            assert guide['seed']!=template['seed'] and guide['model_name']==template['model_name']
            cfg=json.loads(Path(template['config']).read_text())
            name=f'research-v13-completion_guided_hard-{task}-seed{guide["seed"]}-remote{host}-20261011'
            cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
            cfg['agents'][0]['kwargs']['sampling_seed']=guide['seed']
            JobConfig.model_validate(cfg);path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
            cell={k:template[k] for k in ['host','task','arm','agent_timeout_sec','model_name','transport_revision',
                'reference_policy','proposal_policy','gate','gate_uses_primary_response','neutral_invariance_claim','scoring_inputs_recorded']}
            cell.update(seed=guide['seed'],config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
                source_snapshot=str(SOURCE),status='prepared',pid=None,matched_guide_job=guide['job'],
                evaluation_cohort='completion_gate_second_seed_replication',replication='second_existing_guide_seed')
            cells.append(cell)
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text());current['cells']=cells+current['cells']
    current.update(total_trials=len(current['cells']),completion_gate_replications_added_at=datetime.now(timezone.utc).isoformat());save(current)
    out=dict(at=datetime.now(timezone.utc).isoformat(),new_actor_trials=6,cells=cells,source_snapshot=str(SOURCE),
        no_new_base_guide_or_neutral=True,selection_uses_reward=False,
        selection='All three previously registered pilot tasks on both153/161 with their existing second guide seed.',
        reason='Maintain at least four useful live trials on each new host as older pilots finish; obtain paired seed replication.',
        interpretation='Same three task classes repeated, not six new independent tasks. No same-second-seed full-hard Q36 or neutral reruns.')
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=6,design_slots=current['total_trials'])))


if __name__=='__main__':main()
