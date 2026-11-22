"""Twenty unfiltered existing slots for one observed-history critic intervention."""
import json
import os
from pathlib import Path
import shutil
import signal
import time
from datetime import datetime,timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_public_rrm_feedback_v18_source_20261011'
ADDITION=ROOT/'artifacts/research_public_rrm_feedback_v18_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/public_rrm_feedback_native_replay_20261011.json').read_text())
    assert native['passed'] and len(native['probes'])==2
    assert '3 passed' in (ROOT/'logs/public_rrm_feedback_tests_20261011.log').read_text()
    controlled=json.loads((ROOT/'artifacts/public_agent_rrm_native_probe_20261011.json').read_text())
    retrospective=json.loads((ROOT/'artifacts/public_agent_rrm_existing_guide_audit_20261011.json').read_text())
    assert controlled['all_valid'] and controlled['correct_pairs']==4 and retrospective['valid']==20
    assert json.loads((ROOT/'artifacts/local_agent_rrm_service_20261011.json').read_text())['status']=='healthy'
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    prompt=SOURCE/'reward_model_prompt.txt'
    shutil.copyfile(ROOT/'artifacts/public_reagent_reference_20261011/reward_model_prompt.txt',prompt)
    m=json.loads(MANIFEST.read_text());templates=[c for c in m['cells'] if c['arm']=='bounded_thought_guided_hard']
    assert len(templates)==20
    cells=[]
    for template in templates:
        guide=next(c for c in m['cells'] if c['job']==template['matched_guide_job'] and c['arm']=='guide')
        cfg=json.loads(Path(guide['config']).read_text())
        name=f"research-v18-public_rrm_feedback-{guide['task']}-seed{guide['seed']}-remote{guide['host']}-20261011"
        cfg['job_name']=name;actor=cfg['agents'][0]
        actor.update(name='public_rrm_feedback',concurrency_group=name,
            import_path='power_agent.public_rrm_feedback_guide:PublicRRMFeedbackGuide')
        actor['kwargs'].update(rrm_prompt_path=str(prompt),rrm_output_cap=1400,
            feedback_proposal_cap=8192,feedback_timeout_sec=60.)
        # Keep each guide's exact existing frozen experience index and limits.
        assert actor['kwargs']['total_token_limit']==131072
        assert actor['kwargs']['llm_kwargs']['max_tokens']==80000
        assert actor['override_timeout_sec'] is None and cfg['timeout_multiplier']==1.
        JobConfig.model_validate(cfg);path=ROOT/'artifacts'/f'{name}.json'
        path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell={k:guide[k] for k in ['host','task','seed','agent_timeout_sec','model_name']}
        cell.update(arm='public_rrm_feedback',config=str(path),job=str(ROOT/'jobs'/name),
            log=str(ROOT/'logs'/f'{name}.log'),source_snapshot=str(SOURCE),status='prepared',pid=None,
            matched_guide_job=guide['job'],evaluation_cohort='public_rrm_twenty_slot_development',
            transport_revision=guide.get('transport_revision','original_frozen_transport'),
            critic='public_observed_history_Agent_RRM',critic_model='bunny127/Agent-RRM',
            critic_response_cap=1400,proposal_response_cap=8192,
            max_critic_interventions=1,critic_timeout_sec=60.,
            score_threshold_used=False,score_used_as_success_probability=False,
            online_hidden_reward_used=False,neutral_invariance_claim=False,
            stationary_Gibbs_invariance_claim=False,token_counts_across_models_not_equal_currency=True)
        cells.append(cell)
    current=json.loads(MANIFEST.read_text());scheduler=current.get('scheduler_pid')
    if alive(scheduler,MARKER):
        os.kill(scheduler,signal.SIGTERM)
        while alive(scheduler,MARKER):time.sleep(.1)
    current=json.loads(MANIFEST.read_text());current['cells'].extend(cells)
    current['arms'].append('public_rrm_feedback')
    current.update(total_trials=len(current['cells']),public_rrm_feedback_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    out=dict(at=datetime.now(timezone.utc).isoformat(),new_actor_trials=20,new_base_trials=0,
        source_snapshot=str(SOURCE),cells=cells,
        selection='All twenty preceding slots; no reward or critic score filtering.',
        method='One bounded observed-history RRM critique before an empty final confirmation; one guided actor reconsideration. No score threshold, no hypothetical tool result, no online hidden verifier.',
        evidence='Four synthesized pairs ranked correctly;20 existing public guide trajectories show descriptive AUC0.78. Critique may misidentify already repaired historical errors. Two native actor proposals are valid inspections, not demonstrated repairs.',
        cost_semantics='Returned RRM plus actor tokens share131072 whole-output and32768 optional caps; different tokenizers/models, so raw sums are not dollars or equal compute. Separate model usage events retained. Actual GPU cost remains unpriced.',
        actor_guide_indices_preserved=True,official_agent_timeouts=True,
        primary_reply_cap=80000,maximum_concurrency_per_host=8,development_only=True,
        benchmark_gain_claim=False)
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),new_actor_trials=20,new_base_trials=0,design_slots=current['total_trials'])))


if __name__=='__main__':main()
