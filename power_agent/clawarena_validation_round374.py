"""Freeze an independent Claw comparison only after all declared screens finish."""
from datetime import datetime,timezone
import json
from pathlib import Path


def observed_intervention(root,plan,profile):
    recipe=profile.get('recipe') or {}
    anchor=dict(temperature=recipe.get('thought_temperature',1.),
                presence_penalty=recipe.get('thought_presence',.5),top_p=.95,top_k=20)
    for case in plan['cases']:
        if case['profile']!=profile['name'] or case['phase']!='finished':continue
        selected=Path(root)/'cases'/case['id']/'selected.json'
        if not selected.exists():continue
        metadata=Path(json.loads(selected.read_text())['metadata_path'])
        folder=next((p for p in metadata.parents if p.name.startswith('attempt')),None)
        if folder is None:continue
        journal=folder/'sampling_stages.jsonl'
        if not journal.exists():continue
        for line in journal.open():
            stages=[s for s in json.loads(line)['stages'] if s.get('returned_tokens',0)>0]
            if any(any(s['parameters'].get(k,v)!=v for k,v in anchor.items()) for s in stages):return True
            if recipe.get('always_split') and len(stages)>1:return True
    return False


def freeze_validation(plan,report,root,endpoints):
    if plan.get('confirmation_managed_round375'):return False
    if plan.get('validation_selection'):return False
    exploration=[p for p in plan['profiles'] if p.get('seed',111)==111]
    profiles={p['name']:p for p in exploration}
    for case in plan['cases']:
        profile=profiles.get(case['profile'])
        if profile is None:continue
        required=plan['all_tasks'] if profile['scope']=='full' else plan['pilot']
        if case['scenario'] in required and case['phase']!='finished':return False
    completed={r['profile']:r for r in report['profiles'] if r['profile'] in profiles
               and r['valid']==len(plan['all_tasks'])}
    controls=[r for n,r in completed.items() if n.startswith('fixed_') or n=='split_fixed_control']
    candidates=[r for n,r in completed.items() if not n.startswith('fixed_') and n!='split_fixed_control']
    if not controls or not candidates:return False
    control=max(controls,key=lambda r:(r['score']['sms'],r['profile']))
    candidates=sorted(candidates,key=lambda r:(r['score']['sms'],r['profile']),reverse=True)
    candidate=next((r for r in candidates if observed_intervention(root,plan,profiles[r['profile']])),None)
    if candidate is None:return False
    delta=candidate['score']['sms']-control['score']['sms']
    plan['validation_gate_result']=dict(at=datetime.now(timezone.utc).isoformat(),
        candidate=candidate['profile'],control=control['profile'],delta_sms=delta,required_delta=.02)
    if delta<.02:return False
    source=profiles[candidate['profile']]
    reference=profiles[control['profile']]
    selection=dict(at=datetime.now(timezone.utc).isoformat(),candidate_policy=candidate['profile'],
        control_policy=control['profile'],exploratory_seed=111,validation_seed=222,
        candidate_sms=candidate['score']['sms'],control_sms=control['score']['sms'],
        all_declared_exploration_complete=True,observed_intervention=True,
        frozen_before_validation=True,same_scenario_same_endpoint=True,
        candidate_profile='validate_'+candidate['profile']+'_s222',
        control_profile='validate_'+control['profile']+'_s222')
    # Recipes and source snapshots are cloned; no exploratory grades are reused.
    validation=[]
    for original,label in [(reference,'control_profile'),(source,'candidate_profile')]:
        new=json.loads(json.dumps(original))
        new.update(name=selection[label],policy=original['name'],seed=222,scope='full',stage='validation')
        validation.append(new)
    plan['profiles'].extend(validation)
    for i,sid in enumerate(plan['all_tasks']):
        for profile in validation:
            plan['cases'].append(dict(id=profile['name']+'/'+sid,profile=profile['name'],scenario=sid,
                endpoint=endpoints[i%len(endpoints)],phase='queued',attempts=[]))
    plan['validation_selection']=selection
    return True
