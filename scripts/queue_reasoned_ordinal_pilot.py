"""Change the critic on all twenty registered original-policy slots, without new bases."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime,timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_reasoned_ordinal_v15_source_20261011'
ADDITION=ROOT/'artifacts/research_reasoned_ordinal_v15_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/policy_transport_reasoned_judge_native_preflight_20261011.json').read_text())
    assert native['passed'] and len(native['probes'])==2
    assert '10 passed' in (ROOT/'logs/policy_transport_reasoned_judge_tests_20261011.log').read_text()
    assert json.loads((ROOT/'artifacts/arbitrary_proposal_regret_math_20261011.json').read_text())['passed']
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_original_completion_v14_source_20261011/compiled_training_experience.json',SOURCE/'compiled_training_experience.json')
    m=json.loads(MANIFEST.read_text());templates=[c for c in m['cells'] if c['arm']=='original_completion_hard']
    assert len(templates)==20
    cells=[]
    for template in templates:
        cfg=json.loads(Path(template['config']).read_text())
        name=cfg['job_name'].replace('research-v14-original_completion_hard-','research-v15-reasoned_original_hard-')
        cfg['job_name']=name;actor=cfg['agents'][0]
        actor.update(name='reasoned_original_hard',concurrency_group=name,
            import_path='power_agent.policy_transport_reasoned_judge:PolicyTransportReasonedJudge')
        actor['kwargs'].update(experience_index_path=str(SOURCE/'compiled_training_experience.json'),reasoned_critic_tokens=4096)
        assert actor['kwargs']['action_score_timeout_sec']==30.
        assert actor['kwargs']['total_token_limit']==131072 and actor['kwargs']['llm_kwargs']['max_tokens']==80000
        assert cfg['timeout_multiplier']==1. and actor['override_timeout_sec'] is None
        JobConfig.model_validate(cfg);path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell={k:template[k] for k in ['host','task','seed','agent_timeout_sec','model_name','transport_revision','evaluation_cohort','reference_policy','proposal_policy','gate','gate_uses_primary_response','neutral_invariance_claim','densities_cancel_claim','matched_guide_job']}
        cell.update(arm='reasoned_original_hard',config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
            source_snapshot=str(SOURCE),status='prepared',pid=None,matched_fast_original_job=template['job'],
            critic='bounded_T0_reasoning_final_A_B',critic_response_cap=4096,invalid_judge='retain_primary_and_charge_returned_output',
            optional_credit_includes_critic=True,scoring_inputs_recorded=True)
        if template.get('replication'):cell['replication']=template['replication']
        cells.append(cell)
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text());current['cells'].extend(cells)
    current['arms'].append('reasoned_original_hard')
    current.update(total_trials=len(current['cells']),reasoned_judge_added_at=datetime.now(timezone.utc).isoformat());save(current)
    out=dict(at=datetime.now(timezone.utc).isoformat(),new_actor_trials=20,new_base_trials=0,cells=cells,
        source_snapshot=str(SOURCE),selection='All twenty original-policy slots; no reward filtering or benchmark fitting.',
        changed_factor='Reasoned T0 critic with4096 cap replaces two-output-token probability echo. Invalid judgments abstain with all returned usage charged.',
        budget_semantics='Critic and proposals jointly consume the32768 optional token credit and131072 total output limit. Reserving4096 critic tokens can reduce the late-budget eligible domain; not a pure constant-cost judge substitution.',
        official_agent_timeouts=True,maximum_concurrency_per_host=8,online_hidden_reward_used=False,
        condition_for_improvement='Value-weighted wrong-choice regret plus opportunity cost must be below oracle proposal gain; actual quantities are not identified.',development_only=True)
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),new_trials=20,design_slots=current['total_trials'])))


if __name__=='__main__':main()
