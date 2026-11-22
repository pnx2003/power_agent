"""Guided reference/proposal experiment; reuse all registered guide/base slots."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT, MANIFEST, MARKER, save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_guided_pairwise_v10_source_20261011'
ADDITION=ROOT/'artifacts/research_guided_pairwise_v10_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')))
        return
    native=json.loads((ROOT/'artifacts/guided_pairwise_native_preflight_20261011.json').read_text())
    math=json.loads((ROOT/'artifacts/guided_reference_transport_math_20261011.json').read_text())
    assert native['passed'] and math['passed']
    assert {r['host'] for r in native['probes']}=={153,161}
    assert all(r['density_requests']==0 and r['same_native_input_prefix'] for r in native['probes'])
    assert '34 passed' in (ROOT/'logs/guided_pairwise_tests_20261011.log').read_text()
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_pairwise_transport_v8_source_20261011/compiled_training_experience.json',
        SOURCE/'compiled_training_experience.json')
    m=json.loads(MANIFEST.read_text());cells=[]
    pairs=[c for c in m['cells'] if c['arm']=='pair_value']
    assert len(pairs)==14
    for pair in pairs:
        guide=next(c for c in m['cells'] if c['arm']=='guide' and
            (c['host'],c['task'],c['seed'])==(pair['host'],pair['task'],pair['seed']))
        for arm,scale in [('guided_pair_value',1.),('guided_pair_neutral',0.)]:
            cfg=json.loads(Path(guide['config']).read_text())
            name=f'research-v10-{arm}-{pair["task"]}-seed{pair["seed"]}-remote{pair["host"]}-20261011'
            cfg['job_name']=name
            actor=cfg['agents'][0]
            actor.update(name=arm,concurrency_group=name,
                import_path='power_agent.guided_pairwise_action_transport:GuidedPairwiseActionTransport')
            actor['kwargs'].update(experience_use_guide=True,pair_preference_scale=scale,
                action_proposal_tokens=8192,action_score_timeout_sec=30.,
                experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            assert actor['override_timeout_sec'] is None and cfg['timeout_multiplier']==1.
            assert actor['kwargs']['llm_kwargs']['max_tokens']==80000
            assert actor['kwargs']['total_token_limit']==131072
            JobConfig.model_validate(cfg)
            path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
            cell={k:pair[k] for k in ['host','task','seed','agent_timeout_sec','model_name','transport_revision']}
            cell.update(arm=arm,config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
                source_snapshot=str(SOURCE),status='prepared',pid=None,
                evaluation_cohort=pair.get('evaluation_cohort','three_task_dual_model_pilot'),
                matched_guide_job=guide['job'],matched_original_reference_job=pair['job'],
                reference_policy='frozen_guided_policy',proposal_policy='same_guided_full_response',
                reasoning_anchor_tokens=0,density_correction_cancelled=True)
            cells.append(cell)
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):
        os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text())
    current['cells']=cells+current['cells']
    current['arms']+=['guided_pair_value','guided_pair_neutral']
    current.update(total_trials=len(current['cells']),guided_pairwise_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),new_actor_trials=28,
        cells=cells,source_snapshot=str(SOURCE),no_new_guide_or_base=True,
        hidden_reward_used_online=False,actor_parameters_fit=False,
        official_agent_timeouts=True,primary_reply_cap=80000,returned_output_cap=131072,
        optional_output_cap=32768,maximum_host_concurrency=8,
        task_selection='All fourteen already registered full-pair slots; no task removed or selected by its score.',
        development_adaptation='Motivated by full-pair negative results and git-webserver retained trajectory. '
            'This reuses developer tasks and is not held-out confirmation.',
        paired_factor='Value versus neutral changes only the pair preference exponent1 versus0; '
            'both start and propose from the frozen guide policy and request the same critic.',
        comparison_to_old_pair='Changes the reference from unguided to guided and replaces the original/memory conditional-reasoning mixture '
            'with an independent full guided response. The reference/proposal density factor cancels and no density echoes are requested. '
            'This is a complete new method, not a clean isolated reference-only ablation.',
        conditional_math='Correct guided-policy continuation preferences imply one-update reward advantage over guide; '
            'no guarantee versus original base, no arbitrary-RL equivalence, and no resource-cost guarantee.',
        uncertainty='Judge quality, guided prior quality, longer full-response candidate cost, shared service load and deadline effects remain empirical.')
    ADDITION.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=28,design_slots=current['total_trials'])))


if __name__=='__main__':
    main()
