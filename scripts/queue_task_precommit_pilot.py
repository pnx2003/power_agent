"""All twenty existing guide slots: one task-only literal-requirement reminder."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import time

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_task_precommit_v19_source_20261011'
ADDITION=ROOT/'artifacts/research_task_precommit_v19_queue_20261011.json'


def main():
    if ADDITION.exists():print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/task_precommit_native_v3_20261011.json').read_text())
    assert native['passed'] and len(native['rows'])==8
    assert '4 passed' in (ROOT/'logs/task_precommit_tests_20261011.log').read_text()
    math=json.loads((ROOT/'artifacts/frozen_plan_mixture_math_20261011.json').read_text());assert math['passed']
    base_source=ROOT/'artifacts/research_action_boundary_v2_source_20261011'
    for directory in ['power_agent','scripts']:
        shutil.copytree(base_source/directory,SOURCE/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'power_agent/task_precommit_guide.py',SOURCE/'power_agent/task_precommit_guide.py')
    m=json.loads(MANIFEST.read_text());templates=[c for c in m['cells'] if c['arm']=='bounded_thought_guided_hard']
    assert len(templates)==20
    cells=[]
    for template in templates:
        guide=next(c for c in m['cells'] if c['job']==template['matched_guide_job'] and c['arm']=='guide')
        cfg=json.loads(Path(guide['config']).read_text())
        name=f"research-v19-task_precommit-{guide['task']}-seed{guide['seed']}-remote{guide['host']}-20261011"
        cfg['job_name']=name;actor=cfg['agents'][0]
        actor.update(name='task_precommit',concurrency_group=name,
            import_path='power_agent.task_precommit_guide:TaskPrecommitGuide')
        actor['kwargs'].update(precommit_output_cap=1536,precommit_timeout_sec=45.)
        assert actor['kwargs']['total_token_limit']==131072 and actor['kwargs']['llm_kwargs']['max_tokens']==80000
        assert actor['override_timeout_sec'] is None and cfg['timeout_multiplier']==1.
        JobConfig.model_validate(cfg);path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell={k:guide[k] for k in ['host','task','seed','agent_timeout_sec','model_name']}
        cell.update(arm='task_precommit',config=str(path),job=str(ROOT/'jobs'/name),
            log=str(ROOT/'logs'/f'{name}.log'),source_snapshot=str(SOURCE),status='prepared',pid=None,
            matched_guide_job=guide['job'],evaluation_cohort='task_precommit_twenty_slot_development',
            transport_revision=guide.get('transport_revision','original_frozen_transport'),
            reference_policy='frozen_experience_guide',proposal_policy='same_actor_plus_task_literal_reminder')
        cells.append(cell)
    current=json.loads(MANIFEST.read_text());pid=current.get('scheduler_pid')
    if alive(pid,MARKER):
        os.kill(pid,signal.SIGTERM)
        while alive(pid,MARKER):time.sleep(.1)
    current=json.loads(MANIFEST.read_text());current['cells'].extend(cells);current['arms'].append('task_precommit')
    current.update(total_trials=len(current['cells']),task_precommit_added_at=datetime.now(timezone.utc).isoformat());save(current)
    out=dict(at=datetime.now(timezone.utc).isoformat(),new_actor_trials=20,new_base_trials=0,
        source_snapshot=str(SOURCE),cells=cells,
        selection='All twenty previous fixed guide slots; no reward filtering.',
        method='Before any tool interaction, one task-only compiler returns literal original requirement snippets. Only supported snippets are attached; generated advice is discarded. Same frozen experience actor executes normally.',
        cost_semantics='Compiler outputs charged inside131072 total; actual compiler time subtracted from original sampling_budget_sec. Original official agent/verifier timeouts and80000 primary reply cap preserved. Invalid/truncated compiler cost retained; actor falls back to original task.',
        math_scope='Frozen episode-level context mixture preserves environment dynamics; posterior context weights differ from per-step resampling. Neither deployed density correction nor policy-improvement guarantee claimed.',
        development_only=True,benchmark_gain_claim=False,online_hidden_reward_used=False,
        concurrency_by_host=current['concurrency_by_host'])
    ADDITION.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(queue=str(ADDITION),new_actor_trials=20,new_base_trials=0,design_slots=current['total_trials'])))


if __name__=='__main__':main()
