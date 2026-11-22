"""Reuse all twenty guided slots for the bounded-thought echo critic."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime,timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_guided_bounded_thought_v17_source_20261011'
ADDITION=ROOT/'artifacts/research_guided_bounded_thought_v17_queue_20261011.json'


def main():
    if ADDITION.exists():print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/guided_bounded_thought_native_preflight_20261011.json').read_text())
    assert native['passed'] and len(native['probes'])==2
    assert '16 passed' in (ROOT/'logs/guided_bounded_thought_tests_20261011.log').read_text()
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_guided_reasoned_v16_source_20261011/compiled_training_experience.json',SOURCE/'compiled_training_experience.json')
    m=json.loads(MANIFEST.read_text());templates=[c for c in m['cells'] if c['arm']=='reasoned_guided_hard'];assert len(templates)==20
    cells=[]
    for template in templates:
        cfg=json.loads(Path(template['config']).read_text())
        name=cfg['job_name'].replace('research-v16-reasoned_guided_hard-','research-v17-bounded_thought_guided_hard-')
        cfg['job_name']=name;actor=cfg['agents'][0]
        actor.update(name='bounded_thought_guided_hard',concurrency_group=name,
            import_path='power_agent.guided_bounded_thought_judge:GuidedBoundedThoughtJudge')
        actor['kwargs'].update(experience_index_path=str(SOURCE/'compiled_training_experience.json'),reasoned_critic_tokens=1024)
        assert actor['kwargs']['action_score_timeout_sec']==30. and actor['kwargs']['total_token_limit']==131072
        assert actor['kwargs']['llm_kwargs']['max_tokens']==80000 and actor['override_timeout_sec'] is None
        assert cfg['timeout_multiplier']==1.
        JobConfig.model_validate(cfg);path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell={k:template[k] for k in ['host','task','seed','agent_timeout_sec','model_name','transport_revision','evaluation_cohort','reference_policy','proposal_policy','gate','gate_uses_primary_response','neutral_invariance_claim','matched_guide_job']}
        cell.update(arm='bounded_thought_guided_hard',config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
            source_snapshot=str(SOURCE),status='prepared',pid=None,matched_reasoned_guided_job=template['job'],
            critic='bounded_T0_thought_then_sequential_A_B_prefill',critic_response_cap=1024,
            critic_total_output_cap=1026,critic_requests_per_comparison=3,optional_credit_includes_critic=True,
            scoring_inputs_recorded=True,densities_cancel_claim=True)
        if template.get('replication'):cell['replication']=template['replication']
        cells.append(cell)
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text());current['cells'].extend(cells);current['arms'].append('bounded_thought_guided_hard')
    current.update(total_trials=len(current['cells']),bounded_thought_added_at=datetime.now(timezone.utc).isoformat());save(current)
    out=dict(at=datetime.now(timezone.utc).isoformat(),new_actor_trials=20,new_base_trials=0,cells=cells,source_snapshot=str(SOURCE),
        selection='All twenty reasoned guided slots, without reward filtering.',
        cost_semantics='1024 bounded thought plus two charged auxiliary echo outputs; shared32768 optional and131072 total output budget. All three RPCs share30second deadline. Lower scorer reserve changes late-budget domain versus4096-cap reasoned judge.',
        text_conditioned_critic_prefix=True,native_KV_continuation_claim=False,official_agent_timeouts=True,
        maximum_concurrency_per_host=8,online_hidden_reward_used=False,stationary_Gibbs_invariance_claim=False,development_only=True)
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),new_trials=20,design_slots=current['total_trials'])))


if __name__=='__main__':main()
