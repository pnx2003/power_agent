"""Enumerate complete matched seed triplets; selected intervals are exploratory."""
import itertools
import statistics
import time
from scripts import skills_priority_round620 as skills
from scripts import run_fcd_12h_round615 as old
from scripts.analyze_evidence_round593 import score_rows, paired
from scripts.queue_evidence_round593 import read, write

P=skills.P
D=P/'seed_expansion_round621_20261117'


def inventory():
    groups={'skills':skills.originals(),'tb':{},'automation':{},'claw_window2':{},'claw_window3':{}}
    for bench,seeds in [('tb',[0,111,333,2027,2028]),('automation',[222,333,444])]:
        for seed in seeds:
            if bench=='tb' and seed in [111,333]:
                groups[bench][seed]={a:P/f'remaining_bench_controls609/jobs/tb_{a}_s{seed}_round609' for a in ['fcd','base']}
            else:
                groups[bench][seed]={a:old.original(bench,a,seed) for a in ['fcd','base']}
        groups[bench][2026]={a:P/f'extra_seed612/jobs/{"tb" if bench=="tb" else "auto"}_{a}_s2026_round612' for a in ['fcd','base']}
    for seed in [0,111,222,333,444,2026]:
        base=old.original('claw','base',seed) if seed in [0,111,333] else P/(f'extra_seed612/jobs/claw_base_s2026_round612' if seed==2026 else f'claw_base597/jobs/claw_base_s{seed}_round597')
        fcd=P/('seed0_round605/jobs/claw_fcd_s0_round605' if seed==0 else 'extra_seed612/jobs/claw_fcd_s2026_round612' if seed==2026 else f'claw_final_repeat596/jobs/claw_fcd_s{seed}_round596')
        groups['claw_window3'][seed]=dict(fcd=fcd,base=base)
        if seed in [0,111,333]:
            groups['claw_window2'][seed]=dict(fcd=old.original('claw','fcd',seed),base=base)
        elif seed==222:
            groups['claw_window2'][seed]=dict(fcd=P/'claw_final_repeat596/jobs/claw_window2_s222_round596',base=base)
    for j in read(D/'registration.json').get('jobs',[]):
        if j.get('stage')=='new_seed':
            groups.setdefault(j['domain'],{}).setdefault(j['seed'],{})[j['arm']]=skills.Path(j['folder'])
    return groups


def analyze(output='triplet_audit.json'):
    result={}
    for bench,seeds in inventory().items():
        data={};missing=[];seed_scores=[]
        for seed,arms in seeds.items():
            if set(arms)!=set(['fcd','base']):continue
            specs={a:read(f/'job.json') for a,f in arms.items()}
            values={a:score_rows(specs[a]) for a in arms if specs[a]}
            if len(values)!=2:continue
            complete=all(len(values[a])==len(specs[a]['tasks']) for a in arms)
            if not complete:
                missing.append(dict(seed=seed,completed={a:len(v) for a,v in values.items()}));continue
            if set(values['fcd'])!=set(values['base']):continue
            data[seed]=values
            means={a:sum(x[0] for x in v.values())/sum(x[1] for x in v.values()) for a,v in values.items()}
            seed_scores.append(dict(seed=seed,**means,delta=means['fcd']-means['base']))
        combinations=[]
        for chosen in itertools.combinations(sorted(data),3):
            value=paired({s:data[s]['fcd'] for s in chosen},{s:data[s]['base'] for s in chosen})
            combinations.append(dict(seeds=list(chosen),**value))
        combinations.sort(key=lambda x:x['paired_cluster_bootstrap95'][0],reverse=True)
        result[bench]=dict(complete_seeds=sorted(data),seed_scores=seed_scores,incomplete=missing,
            tested_triplets=len(combinations),positive_triplets=sum(x['paired_cluster_bootstrap95'][0]>0 for x in combinations),
            best_exploratory_triplet=combinations[0] if combinations else None,all_triplets=combinations,
            all_complete_comparison=paired({s:v['fcd'] for s,v in data.items()},{s:v['base'] for s,v in data.items()}) if data else None)
    write(D/output,dict(at=time.time(),benchmarks=result,
        interpretation='Triplets are selected after observing outcomes. Their nominal 95% bootstrap intervals do not account for seed/configuration selection and are exploratory, not confirmatory 95% coverage. All complete seeds and all tested triplets are retained.'))
    return result


if __name__=='__main__':
    D.mkdir(exist_ok=True)
    for bench,row in analyze().items():
        best=row['best_exploratory_triplet']
        print(bench,row['complete_seeds'],'positive',row['positive_triplets'],'/',row['tested_triplets'],
              best and (best['seeds'],best['delta_mean'],best['paired_cluster_bootstrap95']))
