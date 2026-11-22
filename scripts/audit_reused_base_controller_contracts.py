"""Read original configs and separate absent fields from known controller laws."""
import json
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')


def contract(path):
    cfg=json.loads(path.read_text())
    agent=cfg['agents'][0]
    kw=agent.get('kwargs',{})
    actor=agent.get('import_path') or agent.get('name')
    diagnostic=actor in (
        'power_agent.diagnostic_experience_power:DiagnosticExperiencePower',
        'power_agent.efficient_experience_power:EfficientExperiencePower')
    practical=actor=='power_agent.practical_experience_mh:PracticalExperienceMH'
    terminus=agent.get('name')=='terminus-2' and not agent.get('import_path')
    row=dict(config=str(path),actor=actor,model=agent['model_name'],
        actor_timeout_sec=agent.get('override_timeout_sec'),
        max_response_tokens=kw.get('llm_kwargs',{}).get('max_tokens'),
        explicit_total_token_limit=kw.get('total_token_limit'),
        explicit_max_turns=kw.get('max_turns'),
        explicit_meaningful_action_limit=kw.get('meaningful_action_limit'),
        explicit_experience_use_guide=kw.get('experience_use_guide'),
        seed=kw.get('sampling_seed'),api_base=kw.get('api_base'),
        inferred_from='Recognized class/config source; not runtime instantiation or missing-field defaulting for arbitrary classes')
    if terminus:
        explicit_turns=next((kw[k] for k in ('max_turns','max_episodes','episodes') if kw.get(k) is not None),None)
        row.update(effective_retained_turn_limit=explicit_turns if explicit_turns is not None else 1000000,
            effective_separate_meaningful_action_limit=None,
            effective_frozen_experience_guide=False,effective_wrapper_total_token_limit=None)
    elif diagnostic:
        arm=kw.get('diagnostic_arm','mh' if 'EfficientExperiencePower' in actor else 'guide')
        row.update(effective_retained_turn_limit=kw.get('max_turns',20),
            effective_separate_meaningful_action_limit=None,
            effective_frozen_experience_guide=arm not in ('base','feedback') and kw.get('experience_use_guide',True),
            effective_wrapper_total_token_limit=kw.get('total_token_limit',65536),
            effective_repeated_action_limit=kw.get('repeated_action_limit',8),diagnostic_arm=arm)
    elif practical:
        row.update(effective_retained_turn_limit=1000000,
            effective_separate_meaningful_action_limit=kw.get('meaningful_action_limit',128),
            effective_frozen_experience_guide=kw.get('experience_use_guide',True),
            effective_wrapper_total_token_limit=kw.get('total_token_limit',65536),
            effective_repeated_action_limit=kw.get('repeated_action_limit',8))
    return row


def main():
    inv=json.loads((ROOT/'artifacts/reusable_base_inventory_20261011.json').read_text())
    paths=[Path(r['config']) for r in inv['configs']]
    paths.append(Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2/config.json'))
    launch=json.loads((ROOT/'artifacts/v83_long_reply_launch_20261011.json').read_text())
    paths.extend(Path(c['config']) for c in launch['cells'] if c['benchmark']=='tb21')
    rows=[contract(p) for p in dict.fromkeys(paths)]
    historical=next(r for r in rows if '/tb-2-1-qwen-full2/'in r['config'])
    score=json.loads(Path(historical['config']).with_name('result.json').read_text())
    official_root_means=[m['mean'] for e in score['stats']['evals'].values() for m in e['metrics']]
    report=dict(read_only=True,actor_calls=0,VM_calls=0,configs=len(rows),rows=rows,
        original_historical_2h=dict(config=historical['config'],reported_root_metrics=official_root_means,
            n_total_trials=score['n_total_trials'],n_errored_trials=score['stats']['n_errored_trials'],
            n_retries=score['stats']['n_retries'],controller=historical),
        source_evidence=['power_agent/practical_experience_mh.py __init__ overwrites max_turns1e6 and checks meaningful actions128',
            'power_agent/diagnostic_experience_power.py checks retained len against _max_episodes and loop/token guards',
            'power_agent/diagnostic_experience_power.py _run_agent_loop bypasses frozen guide for base/feedback; feedback may still append public-state conditional lessons',
            'power_agent/incremental_mcmc_power_smc.py default max_turns20; reviewed base configs explicitly set80',
            'Harbor Terminus2 __init__ no max_turns/max_episodes defaults1e6; no custom meaningful_action_limit wrapper'],
        limitations=['Absent meaningful_action_limit does not prove unbounded turns; v78/v80 reused base configs explicitly limit retained turns80.',
            'Inventory experience_use_guide=true default does not mean a bare Terminus2 base used our guide.',
            'Historical7200sec/reply80000 Terminus2 has no custom128-action guard or wrapper total-token cap; it is not the same actor protocol as v83.',
            'This readback does not causally attribute accuracy differences or certify arbitrary unrecognized class defaults; original runtime metadata takes priority.',
            'Effective defaults describe current source interpretation of the archived config; historical installed Harbor version is not certified by the config alone.',
            'No original inventory, configs, task rewards or running jobs were changed.'])
    p=ROOT/'artifacts/reused_base_controller_contracts_readback_20261011.json'
    p.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(p),configs=len(rows),original_historical_2h=report['original_historical_2h'])))


if __name__=='__main__':main()
