"""Pre-register pure ordinal selection on every already registered guided slot."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime,timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_hard_guided_v11_source_20261011'
ADDITION=ROOT/'artifacts/research_hard_guided_v11_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')))
        return
    native=json.loads((ROOT/'artifacts/hard_guided_pairwise_native_preflight_20261011.json').read_text())
    math=json.loads((ROOT/'artifacts/guided_ordinal_selection_math_20261011.json').read_text())
    assert native['passed'] and math['passed'] and math['distributions']==1024
    assert {r['host'] for r in native['probes']}=={153,161}
    assert '36 passed' in (ROOT/'logs/hard_guided_pairwise_tests_20261011.log').read_text()
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_guided_pairwise_v10_source_20261011/compiled_training_experience.json',
        SOURCE/'compiled_training_experience.json')
    m=json.loads(MANIFEST.read_text());cells=[]
    templates=[c for c in m['cells'] if c['arm']=='guided_pair_value']
    assert len(templates)==14
    for template in templates:
        cfg=json.loads(Path(template['config']).read_text())
        name=cfg['job_name'].replace('research-v10-guided_pair_value-','research-v11-guided_pair_hard-')
        cfg['job_name']=name
        actor=cfg['agents'][0]
        actor.update(name='guided_pair_hard',concurrency_group=name,
            import_path='power_agent.hard_guided_pairwise_action_transport:HardGuidedPairwiseActionTransport')
        actor['kwargs']['experience_index_path']=str(SOURCE/'compiled_training_experience.json')
        assert actor['kwargs']['pair_preference_scale']==1.
        assert actor['override_timeout_sec'] is None and cfg['timeout_multiplier']==1.
        assert actor['kwargs']['total_token_limit']==131072 and actor['kwargs']['llm_kwargs']['max_tokens']==80000
        JobConfig.model_validate(cfg)
        path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        c={k:template[k] for k in ['host','task','seed','agent_timeout_sec','model_name','transport_revision','evaluation_cohort']}
        c.update(arm='guided_pair_hard',config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
            source_snapshot=str(SOURCE),status='prepared',pid=None,decision_rule='higher_pair_preference_wins_ties_propose',
            matched_soft_guided_job=template['job'],matched_guide_job=template['matched_guide_job'],
            reference_policy='frozen_guided_policy',proposal_policy='same_guided_full_response',
            density_correction_cancelled=True,scoring_inputs_recorded=True)
        cells.append(c)
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text())
    current['cells']=cells+current['cells'];current['arms'].append('guided_pair_hard')
    current.update(total_trials=len(current['cells']),hard_guided_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    out=dict(created_at=datetime.now(timezone.utc).isoformat(),new_actor_trials=14,cells=cells,
        source_snapshot=str(SOURCE),no_new_base_guide_or_neutral=True,
        hidden_reward_used_online=False,actor_parameters_fit=False,official_agent_timeouts=True,
        primary_reply_cap=80000,returned_output_cap=131072,maximum_host_concurrency=8,
        selection='Every one of the fourteen guided-reference slots, without filtering tasks by observed reward.',
        paired_factor='Same guided primary/proposal, canonical critic, caps and density cancellation. '
            'Changes the soft odds acceptance to deterministic higher-preference selection. '
            'Also records the exact comparison prompt for future offline replay; existing frozen actors remain unchanged.',
        development_adaptation='Exploratory next rule, motivated by mathematical ordinal bounds and interim guided results; not held-out confirmation.',
        conditional_math='Oracle direction hard selection gains D/2 and dominates soft odds on the same pair. '
            'Actual gain D*(value-weighted-direction-accuracy-1/2); wrong directions are amplified. Search cost is excluded.',
        uncertainty='True within-state guided continuation Q and value-weighted direction accuracy are unknown. '
            'No general scalar posterior or stable benchmark improvement claim.')
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=14,design_slots=current['total_trials'])))


if __name__=='__main__':main()
