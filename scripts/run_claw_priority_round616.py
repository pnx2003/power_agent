"""Claw confirmation first; matched Auto/TB gate development with fixed seeds."""
import json
from pathlib import Path
import time

from scripts import run_fcd_12h_round615 as core
from scripts.queue_evidence_round593 import read,write
from scripts.analyze_evidence_round593 import score_rows

R,P,PY=core.R,core.P,core.PY
D=P/'fcd_claw_priority_round616_20261117'
core.D=D
core.SEEDS={k:v for k,v in core.SEEDS.items() if k in ('claw','automation','tb')}
ORIGINAL_REPORT=core.report


def clone(source,bench,variant,seed,tasks=None,config=None,mode='main',stage='development'):
    name=f'{bench}_{variant}_{stage}_s{seed}_round616'
    folder=D/'jobs'/name
    if not (folder/'job.json').exists():
        core.preparation.D=D
        changes=dict(runner_script='run_priority_job_round616.py')
        if bench=='claw':
            changes['omni_api_base552']='http://127.0.0.1:18912/v1'
        if config:
            changes.update(selective_feedback615=config,selective_ablation615=mode)
        core.preparation.clone(source,name,seed,19720+len(list((D/'jobs').glob('*/job.json'))),tasks=tasks,changes=changes)
    return core.row(folder,bench,stage,variant,seed)


def make_gate(bench,variant,seed,source,tasks=None,stage='development',mode='main'):
    j=clone(source,bench,variant,seed,tasks=tasks,stage=stage)
    spec=read(Path(j['spec']))
    if bench=='automation':
        spec.update(feedback_gate616='search_guarded' if variant.startswith('search_guarded') else 'matched',feedback_ablation616=mode)
    else:
        spec.update(agent_import_path='power_agent.tb21_feedback_gate_entry_round616:FeedbackGateAgent',
                    policy_overrides=dict(gate_window616=1 if variant.startswith('gate_w1') else 2,component616=mode))
    for key in ['selective_feedback615','selective_ablation615']:
        spec.pop(key,None)
    write(Path(j['spec']),spec)
    return j


def prepare():
    if (D/'protocol.json').exists():
        return
    jobs=read(D/'registration.json')['jobs']
    for bench in core.SEEDS:
        for arm in ['fcd','base']:
            jobs.extend(core.row(core.original(bench,arm,s),bench,'incumbent',arm,s) for s in core.SEEDS[bench])
    config=read(P/'fcd_12h_round615_20261116/jobs/claw_selective_w2_development_s1717_round615/job.json')['selective_feedback615']
    for mode in core.MODES:
        jobs.append(clone(core.original('claw','fcd',0),'claw','selective_w2_'+mode,0,config=config,mode=mode,stage='matched_ablation'))
    development={}
    for bench in ['automation','tb']:
        old=D.parent/('fcd_refinement_round614' if bench=='automation' else 'fcd_12h_round615_20261116')
        for variant in ['base','current']:
            folder=old/'jobs'/(f'automation_{variant}_dev_s111_round614' if bench=='automation' else f'tb_{variant}_development_s1717_round615')
            jobs.append(core.row(folder,bench,'development',variant))
        spec=read(Path(jobs[-1]['spec']))
        development[bench]=dict(seed=spec['seed'],tasks=spec['tasks'])
        variants=['matched_gate','search_guarded'] if bench=='automation' else ['gate_w2','gate_w1']
        for variant in variants:
            jobs.append(make_gate(bench,variant,spec['seed'],core.original(bench,'fcd',core.SEEDS[bench][0]),spec['tasks']))
    old=read(P/'fcd_12h_round615_20261116/registration.json')['jobs']
    jobs.extend(j for j in old if j['domain'] in core.SEEDS and j['stage']=='legacy_ablation')
    write(D/'registration.json',dict(jobs=list({j['id']:j for j in jobs}.values())))
    write(D/'protocol.json',dict(at=time.time(),window=read(D/'window.json'),development=development,
        variants=dict(automation=['matched_gate','search_guarded'],tb=['gate_w2','gate_w1']),
        confirmation_seeds=core.SEEDS,ablation_seeds={k:core.ABLATION_SEED[k] for k in core.SEEDS},
        objective='Prioritize Claw selective_w2 on the full fixed three-seed roster; isolate recovery-gate changes on Auto/TB without changing incumbent decoding anchors or coupling.',
        selection='Auto/TB: all four development arms must finish. Freeze a candidate only if its complete paired development mean strictly exceeds both incumbent and Base. Six-hour development admission cutoff, eleven-hour last new-job admission, twelve-hour compute cap.',
        claw='Selected from the complete, historically observed eight-scenario seed1717 development set. New full-roster FCD seed0/111/333 runs; same historical Base seeds. No substitution by observed confirmation scores.',
        inference='Keep the original nominal two-sided 95% paired seed/task-cluster bootstrap. Retain every valid score, including zero; no selection of seeds or tasks to force positivity. Single-seed ablations are labeled as such. Development and multiple comparisons limit inferential claims.',
        budgets='Model, prompts, tools, per-task step/token/time limits and official scoring retained. New controls remove one component of the frozen method.',
        reuse='Historical paired Base/old-FCD and previously completed controls are reused and labeled. No prior results are overwritten.'))
    write(D/'decisions.json',dict(claw=dict(at=time.time(),status='frozen_for_confirmation',winner='selective_w2',
        means=dict(base=.4791666666666667,current=.4375,selective_w1=.5208333333333334,selective_w2=.6041666666666666),
        development_scenarios=8,development_seed=1717)))


def evaluate(jobs,counts,decisions):
    protocol=read(D/'protocol.json')
    for bench in ['automation','tb']:
        if bench in decisions:
            continue
        dev=[j for j in jobs if j['domain']==bench and j['stage']=='development']
        if not all(counts.get(j['id'],0)>=j['planned'] for j in dev):
            if time.time()-protocol['window']['start_epoch']>=6*3600:
                decisions[bench]=dict(at=time.time(),status='development_incomplete_retain_incumbent')
            continue
        tasks=protocol['development'][bench]['tasks']
        values={j['variant']:score_rows(j) for j in dev}
        means={k:sum(v[t][0] for t in tasks)/sum(v[t][1] for t in tasks) for k,v in values.items()}
        winner=max(protocol['variants'][bench],key=lambda x:means[x])
        qualifies=means[winner]>max(means['base'],means['current'])
        decisions[bench]=dict(at=time.time(),means=means,winner=winner,
            status='frozen_for_confirmation' if qualifies else 'no_development_improvement_retain_incumbent')
        if qualifies:
            for seed in core.SEEDS[bench]:
                jobs.append(make_gate(bench,winner,seed,core.original(bench,'fcd',seed),stage='confirmation'))
            for mode in core.MODES:
                seed=core.ABLATION_SEED[bench]
                jobs.append(make_gate(bench,winner+'_'+mode,seed,core.original(bench,'fcd',seed),stage='matched_ablation',mode=mode))
        write(D/'registration.json',dict(jobs=jobs))
    write(D/'decisions.json',decisions)


def report(jobs,counts,decisions,final=False,output=None):
    ORIGINAL_REPORT(jobs,counts,decisions,final=final,output=output)
    path=D/(output or ('final_report.json' if final else 'results.json'))
    result=read(path)
    for bench,row in result['benchmarks'].items():
        confirmed=[j for j in jobs if j['domain']==bench and j['stage']=='confirmation']
        row['configuration']=confirmed[0]['variant'] if confirmed else 'incumbent'
    write(path,result)


core.prepare=prepare
core.evaluate=evaluate
core.report=report

if __name__=='__main__':
    core.main()
