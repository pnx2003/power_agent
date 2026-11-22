"""Audit a nominal-decoder mismatch and validate corrections in separate runs."""
import copy
from pathlib import Path
import shutil
import time
from scripts import seed_expansion_round621 as queue
from scripts import prepare_fcd_refinement_round614 as prep
from scripts.analyze_evidence_round593 import score_rows, paired
from scripts.queue_evidence_round593 import read, write

R,P=queue.R,queue.P
D=P/'matched_repair_round622_20261118'


def make(source,domain,variant,seed,tasks=None,stage='repair_development',settings=None):
    prep.D=D
    name=f'{domain}_{variant}_{stage}_s{seed}_round622'
    workers=2 if stage=='repair_confirmation' else 1
    config=dict(endpoint=queue.ENDPOINT,endpoints=[queue.ENDPOINT],endpoint_caps538={queue.ENDPOINT:12},
        concurrency=workers,live_trial_limit=workers,per_backend_live_trial_limit=workers,environment_preparation_limit=workers)
    config.update(settings or {})
    new=prep.clone(source,name,seed,20200+len(list((D/'jobs').glob('*/job.json'))),tasks=tasks,changes=config)
    j=queue.row(Path(new['folder']),domain,variant,stage,-1)
    j['repair_concurrency622']=workers
    spec=read(Path(j['spec']));source_tree=Path(spec['source_snapshot'])
    shutil.copyfile(R/'power_agent/tb21_matched_base_round622.py',source_tree/'power_agent/tb21_matched_base_round622.py')
    return j


def prepare():
    D.mkdir(exist_ok=True)
    if (D/'protocol.json').exists():return
    tasks={}
    for domain in ['tb','skills']:
        old=P/('fcd_12h_round615_20261116/jobs/tb_base_development_s1717_round615' if domain=='tb' else 'fcd_refinement_round614/jobs/skills_base_dev_s1717_round614')
        tasks[domain]=read(old/'job.json')['tasks']
    write(D/'protocol.json',dict(at=time.time(),development_seed=1718,tasks=tasks,
        task_selection='Reuse twelve evenly spaced tasks per benchmark, with a fresh development seed.',
        tb_finding='Actual FCD non-recovery requests used T1/presence0.5; Base used T0.6/presence0. This confounds the recovery mechanism contrast.',
        tb_candidates=dict(anchor_only='Match nominal thought/action and precision-thought parameters to Base; preserve original active recovery parameters.',
            matched_mild='Match nominal T0.6/p0; adaptive thought delta0.35/presence0.25, precision action T0.4/p0; original public triggers and window2.'),
        skills_finding='The launch and effective configuration confirm with-skill/task-bundled skills. New seeds have 18-28 official timeouts per arm; no evidence yet of wrong model or wrong skill mode.',
        skills_candidate='Reuse selective public-feedback gate, window1, error_streak2, mild recovery; compare against fresh Base and original FCD at identical concurrency1.',
        confirmation_seeds=[2040,2041,2042],selection='After every development arm completes, choose one candidate only if strictly above both fresh Base and original FCD. Freeze before full new-seed paired runs. Report failure otherwise.',
        scoring='Keep original model, prompts, skills, tools, evaluator, budgets and every valid zero. Old results are retained; corrected variants are a separate configuration.',
        stopping='Continue under the user-authorized indefinite queue; do not select or stop based on positive confidence intervals.'))
    jobs=[]
    for domain in ['tb','skills']:
        sources={a:(queue.old.original('tb',a,2027) if domain=='tb' else queue.skills.originals()[111][a]) for a in ['fcd','base']}
        for variant in ['base','current']:
            jobs.append(make(sources['base' if variant=='base' else 'fcd'],domain,variant,1718,tasks[domain]))
        if domain=='tb':
            for variant in ['anchor_only','matched_mild']:
                jobs.append(make(sources['fcd'],domain,variant,1718,tasks[domain],settings=dict(
                    agent_import_path='power_agent.tb21_matched_base_round622:MatchedBaseAgent',
                    policy_overrides=dict(matched_variant622=variant))))
        else:
            config=dict(window=1,error_streak=2,loop_repeats=2,delta=.35,presence=.25,precision=.4,
                action_cooling=.1,thought_anchor=.6,action_anchor=.6)
            jobs.append(make(sources['fcd'],domain,'selective_mild',1718,tasks[domain],settings=dict(
                selective_feedback615=config,selective_ablation615='main',runner_script='run_priority_job_round615.py')))
    reg=read(queue.D/'registration.json');reg['jobs'].extend(jobs);write(queue.D/'registration.json',reg)
    write(D/'registration.json',dict(jobs=jobs))


def advance(jobs):
    if not (D/'protocol.json').exists():return
    decisions=read(D/'decisions.json')
    changed=False
    for domain in ['tb','skills']:
        dev=[j for j in jobs if j['domain']==domain and j['stage']=='repair_development']
        if domain in decisions or not dev or not all(len(score_rows(j))==j['planned'] for j in dev):continue
        values={j['arm']:score_rows(j) for j in dev}
        means={k:sum(x[0] for x in v.values())/len(v) for k,v in values.items()}
        candidates=['warm_mild'] if domain=='tb' else [k for k in means if k not in ['base','current']]
        winner=max(candidates,key=lambda k:means[k])
        controls=[means['base'],means['current']]+([means['static_warm']] if domain=='tb' and 'static_warm' in means else [])
        qualifies=means[winner]>max(controls)
        decisions[domain]=dict(at=time.time(),means=means,winner=winner,status='frozen_for_confirmation' if qualifies else 'no_development_improvement')
        if qualifies:
            selected=next(j for j in dev if j['arm']==winner);spec=read(Path(selected['spec']))
            for seed in [2040,2041,2042]:
                for arm in ['fcd','base']:
                    source=queue.old.original('tb',arm,2027) if domain=='tb' else queue.skills.originals()[111][arm]
                    settings={}
                    if arm=='fcd':
                        keys=['agent_import_path','policy_overrides'] if domain=='tb' else ['selective_feedback615','selective_ablation615','runner_script']
                        settings={k:spec[k] for k in keys if k in spec}
                    jobs.append(make(source,domain,arm,seed,stage='repair_confirmation',settings=settings))
        changed=True
    if changed:
        write(D/'decisions.json',decisions);write(queue.D/'registration.json',dict(jobs=jobs))
    result={}
    for domain in ['tb','skills']:
        rows=[j for j in jobs if j['domain']==domain and j['stage'].startswith('repair_')]
        confirmed=[j for j in rows if j['stage']=='repair_confirmation']
        complete=bool(confirmed) and all(len(score_rows(j))==j['planned'] for j in confirmed)
        result[domain]=dict(decision=decisions.get(domain),jobs=[dict(id=j['id'],seed=j['seed'],arm=j['arm'],stage=j['stage'],completed=len(score_rows(j)),planned=j['planned']) for j in rows],
            comparison=paired({j['seed']:score_rows(j) for j in confirmed if j['arm']=='fcd'},
                              {j['seed']:score_rows(j) for j in confirmed if j['arm']=='base'}) if complete else None)
    write(D/'results.json',dict(at=time.time(),benchmarks=result))
