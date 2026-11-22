"""Complete the primary-policy by critic design on twenty existing guided slots."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime,timezone
from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_guided_reasoned_v16_source_20261011'
ADDITION=ROOT/'artifacts/research_guided_reasoned_v16_queue_20261011.json'


def main():
    if ADDITION.exists():print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/guided_completion_reasoned_native_preflight_20261011.json').read_text())
    assert native['passed'] and len(native['probes'])==4
    assert '13 passed' in (ROOT/'logs/guided_completion_reasoned_tests_20261011.log').read_text()
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_completion_gate_v13_source_20261011/compiled_training_experience.json',SOURCE/'compiled_training_experience.json')
    m=json.loads(MANIFEST.read_text());templates=[c for c in m['cells'] if c['arm']=='completion_guided_hard'];assert len(templates)==20
    cells=[]
    for template in templates:
        cfg=json.loads(Path(template['config']).read_text());name=cfg['job_name'].replace('research-v13-completion_guided_hard-','research-v16-reasoned_guided_hard-')
        cfg['job_name']=name;actor=cfg['agents'][0]
        actor.update(name='reasoned_guided_hard',concurrency_group=name,
            import_path='power_agent.guided_completion_reasoned_judge:GuidedCompletionReasonedJudge')
        actor['kwargs'].update(experience_index_path=str(SOURCE/'compiled_training_experience.json'),reasoned_critic_tokens=4096,experience_use_guide=True)
        assert actor['kwargs']['action_score_timeout_sec']==30. and actor['kwargs']['total_token_limit']==131072
        assert actor['kwargs']['llm_kwargs']['max_tokens']==80000 and actor['override_timeout_sec'] is None
        assert cfg['timeout_multiplier']==1.
        JobConfig.model_validate(cfg);path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        original=next(c for c in m['cells'] if c['arm']=='reasoned_original_hard' and (c['host'],c['task'],c['seed'])==(template['host'],template['task'],template['seed']))
        cell={k:template[k] for k in ['host','task','seed','agent_timeout_sec','model_name','transport_revision','evaluation_cohort','reference_policy','proposal_policy','gate','gate_uses_primary_response','neutral_invariance_claim','matched_guide_job']}
        cell.update(arm='reasoned_guided_hard',config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),source_snapshot=str(SOURCE),status='prepared',pid=None,
            matched_fast_guided_job=template['job'],matched_reasoned_original_job=original['job'],
            critic='bounded_T0_reasoning_final_A_B',critic_response_cap=4096,optional_credit_includes_critic=True,
            scoring_inputs_recorded=True,densities_cancel_claim=True)
        if template.get('replication'):cell['replication']=template['replication']
        cells.append(cell)
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text());current['cells'].extend(cells);current['arms'].append('reasoned_guided_hard')
    current.update(total_trials=len(current['cells']),guided_reasoned_added_at=datetime.now(timezone.utc).isoformat());save(current)
    out=dict(at=datetime.now(timezone.utc).isoformat(),new_actor_trials=20,new_base_trials=0,cells=cells,source_snapshot=str(SOURCE),
        selection='All twenty original completion-guided slots, without reward filtering.',
        design='Existing guided-fast, original-fast and original-reasoned cells plus guided-reasoned complete a primary-policy/critic development design. Future policies and induced histories differ with primary-policy setting.',
        cost_semantics='Same4096 reasoning cap,30second score timeout, shared32768 optional and131072 total output budget as original-reasoned. Larger scorer reserve can change late-budget domain versus fast guided.',
        official_agent_timeouts=True,maximum_concurrency_per_host=8,online_hidden_reward_used=False,
        stationary_Gibbs_invariance_claim=False,development_only=True)
    ADDITION.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(queue=str(ADDITION),new_trials=20,design_slots=current['total_trials'])))


if __name__=='__main__':main()
