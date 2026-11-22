"""Fixed logged zero-policy actions: weak-context logits, then offline screening."""
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys

import httpx
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from power_agent.biased_anchor_features_round141 import variable_anchor_features
from power_agent.context_contrast_round145 import contrast_target
from power_agent.off_policy_value_screen_round140 import evaluate_trace
from scripts.shared_endpoint_actor_reservations import acquire,release

ART=ROOT/'artifacts';DEST=ART/'context_contrast_screen_round145_20261016';API='http://127.0.0.1:18610/v1'

def save(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)

def analyze(protocol):
    episodes=[]
    for trajectory in protocol['trajectories']:
        decisions=[]
        for case_id in trajectory['case_ids']:
            c=protocol['cases'][case_id];features=json.loads((DEST/(str(case_id)+'.json')).read_text())['features']
            scores,target=contrast_target(c['probabilities'],features,c['anchors'])
            decisions.append(dict(probabilities=c['probabilities'],values=scores,target_probabilities=target,
                control_values=c['old_critic_values'],selected_index=c['selected_index']))
        episodes.append(dict(task=trajectory['task'],reward=trajectory['reward'],decisions=decisions))
    n=len(episodes);draws=np.random.default_rng(2026101600).integers(n,size=(4000,n));curves=[];records=[]
    def summary(values):
        a=np.array(values);return dict(mean=float(a.mean()),task_bootstrap_95_interval=np.quantile(a[draws].mean(axis=1),[.025,.975]).tolist())
    for alpha in [0.,.01,.05,.1,.25,.5,1.]:
        estimates=[evaluate_trace(e['decisions'],e['reward'],kind='exponential',strength=1.,alpha=alpha) for e in episodes]
        w=np.array([e['weight'] for e in estimates])
        curves.append(dict(alpha=alpha,ordinary_IS=summary([e['ordinary_IS_difference'] for e in estimates]),DR=summary([e['DR_difference'] for e in estimates]),
            effective_sample_size=float(w.sum()**2/(w@w)),mean_weight=float(w.mean()),maximum_weight=float(w.max())))
        if alpha==1.:records=[dict(task=t['task'],reward=t['reward'],**e) for t,e in zip(episodes,estimates)]
    result=dict(at=datetime.now(timezone.utc).isoformat(),complete=True,trajectories=n,sites=len(protocol['cases']),
        gradients={k:summary([r[k] for r in records]) for k in ['gradient_raw','gradient_state_baseline','gradient_DR']},curves=curves,records=records,
        primary_alpha=1.,score_clip=2.,short_context_tokens=64,online_deployed=False,
        scope='Fixed completed-only clipped-zero cohort. Offline IS/DR and task bootstrap are exploratory; not native performance, a Q-error certificate or selected final answers.',
        objective='Inside support, exact KL-regularized density-contrast objective; actual task success is separately tested, not implied by maximizing this score.')
    save(DEST/'analysis.json',result);print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))

async def main():
    DEST.mkdir(exist_ok=True);pp=DEST/'protocol.json'
    if pp.exists():protocol=json.loads(pp.read_text())
    else:
        study=json.loads((ART/'prefix_value_study_round128_20261016.json').read_text());cases=[];trajectories=[]
        for r in sorted(study['records'],key=lambda r:r['task']):
            if r['arm']!='process_zero' or not r['official_valid']:continue
            steps=Path(r['outcome']).parent/'agent/online_value_steps.jsonl';ids=[]
            for line in steps.read_text().splitlines():
                s=json.loads(line);assert s['beta']==0.;i=len(cases);ids.append(i)
                cases.append(dict(case_id=i,task=r['task'],prefix_tail_ids=s['prefix_tail_ids'],anchors=s['candidate_token_ids'],
                    probabilities=s['base_probabilities_on_support'],old_critic_values=s['process_values'],selected_index=s['selected_index']))
            trajectories.append(dict(task=r['task'],reward=r['reward'],outcome=r['outcome'],case_ids=ids))
        protocol=dict(registered_at=datetime.now(timezone.utc).isoformat(),source_at=study['at'],cases=cases,trajectories=trajectories,
            short_context_tokens=64,score_clip=2.,primary_alpha=1.,
            policy='Within non-stopping top8, q_S proportional to p_S*exp(clip(center_p(log p_S-log p_short),-2,2)); preserve native stopping-token and outside-S mass.',
            model='Frozen Qwen3.5-35B-A3B for both views; short view consists of exact last64 native IDs alone, no task or review prompt.',
            selection='All scored zero trajectories available at this timestamp, every recorded decision including unpublished replies. No success/score filtering.',
            caveats='Completion-dependent cohort, common fixed seed, clipped logging policy. Primary contrast predetermined before short-context scores; no parameter search or task selection by result.',
            related_source='https://arxiv.org/abs/2305.14739')
        save(pp,protocol)
    sp=DEST/'state.json';previous=json.loads(sp.read_text()) if sp.exists() else {};costs=previous.get('costs') or dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    state=dict(pid=os.getpid(),phase='waiting_one_local_slot',completed=0,planned=len(protocol['cases']),costs=costs);save(sp,state)
    claim=None
    while claim is None:
        claim=acquire(API,1,'context-contrast-logits-round145','prefix-policy-offline-screen')
        if claim is None:await asyncio.sleep(3)
    state['phase']='scoring_fixed_short_contexts';save(sp,state)
    try:
        pending=[]
        for c in protocol['cases']:
            if (DEST/(str(c['case_id'])+'.json')).exists():state['completed']+=1
            else:pending.append(c)
        async with httpx.AsyncClient(trust_env=False,timeout=120.) as client:
            for start in range(0,len(pending),8):
                batch=pending[start:start+8]
                def record(event):
                    if event['event']=='request':costs['requests']+=1
                    else:
                        costs['responses']+=1;costs['known_input_tokens']+=sum(m['prompt_tokens'] for m in event['usage']);costs['known_output_tokens']+=sum(m['completion_tokens'] for m in event['usage'])
                    with (DEST/'physical-rpc.jsonl').open('a') as stream:stream.write(json.dumps(dict(case_ids=[c['case_id'] for c in batch],**event))+'\n')
                    save(sp,state)
                features,_=await variable_anchor_features(client,API,[c['prefix_tail_ids'] for c in batch],[c['anchors'] for c in batch],record=record)
                for c,f in zip(batch,features,strict=True):save(DEST/(str(c['case_id'])+'.json'),dict(case_id=c['case_id'],features=f))
                state['completed']+=len(batch);save(sp,state)
        state['phase']='complete';save(sp,state);analyze(protocol)
    except BaseException as error:
        state.update(phase='error',error=dict(type=type(error).__name__,message=str(error)));save(sp,state);raise
    finally:release(claim['token'],'context_contrast_screen_finished')

if __name__=='__main__':
    if '--analyze' in sys.argv:analyze(json.loads((DEST/'protocol.json').read_text()))
    else:asyncio.run(main())
