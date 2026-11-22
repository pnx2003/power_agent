"""Replace the DLC service on its existing node after all current actors finish."""
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import httpx

ROOT=Path('/cpfs01/pnx/power_agent');sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live
ART=ROOT/'artifacts';REMOTE='http://109.22.128.147:18600/v1';OLD='dlc1hzqscrhzlo4b'
STATE=ART/'remote147_patch_activation_round134_20261016.json'
PAUSE=ART/'prefix_value_paused_endpoints_round129_20261016.json'
GATE=ART/'remote147_replacement_boot_allowed_round134_20261016.json'

def save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)

def api(method,path,body=None):
    args=['aliyun','pai-dlc',method,path]
    if body is not None:args+=['--body',json.dumps(body)]
    response=subprocess.run(args,capture_output=True,text=True,timeout=25)
    if response.returncode:raise RuntimeError('DLC '+method+' failed: '+response.stderr[:1200])
    return json.loads(response.stdout)

def get_server_info():
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(REMOTE.removesuffix('/v1')+'/health',timeout=3) as r:
            if r.status!=200:return None
        with opener.open(REMOTE.removesuffix('/v1')+'/get_server_info',timeout=3) as r:return json.loads(r.read())
    except OSError:return None

def stop_old_if_running():
    old=api('GET','/api/v1/jobs/'+OLD)
    if old['Status']=='Running':
        try:api('POST','/api/v1/jobs/'+OLD+'/stop')
        except RuntimeError:
            if api('GET','/api/v1/jobs/'+OLD)['Status'] not in ('Stopped','Failed','Succeeded'):raise

async def verify_runtime():
    from scripts import recover_prefix_remote147_round132 as recovery
    from power_agent.prefix_value_decoding_round127 import success_probability
    from scripts.shared_endpoint_actor_reservations import acquire,release
    from tokenizers import Tokenizer
    recovery.RPC=ART/'remote147_patch_normal_checks_rpc_round134_20261016.jsonl'
    ordinary=await recovery.proof()
    claim=acquire(REMOTE,1,'remote147-runtime-patch-proof-round134','prefix-value-runtime-proof')
    assert claim is not None
    events=[]
    try:
        tokenizer=Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json')
        context=tokenizer.encode('<|im_start|>user\nReturn a JSON command that prints 4.\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n',add_special_tokens=False).ids
        async with httpx.AsyncClient(trust_env=False,timeout=120) as client:
            async def post(payload):
                events.append(dict(event='request',payload=payload))
                response=await client.post(REMOTE.removesuffix('/v1')+'/generate',json=payload)
                response.raise_for_status();rows=response.json()
                if not isinstance(rows,list):rows=[rows]
                events.append(dict(event='response',usage=[r['meta_info'] for r in rows]));return rows
            # One requested-token sequence plus one ordinary sequence: the exact
            # optional-list mixture that crashed the previous prefill helper.
            rows=await post(dict(input_ids=[context+[32],context+[33]],sampling_params=dict(max_new_tokens=0,temperature=1.,top_p=1.,top_k=-1),
                return_logprob=True,logprob_start_len=[len(context)-1]*2,token_ids_logprob=[[32,33],None]))
            assert len(rows)==2 and all(r['meta_info']['completion_tokens']==0 for r in rows)
            label_scores=[r['meta_info']['input_token_logprobs'][-1][0] for r in rows]
            descriptors=json.loads((ART/'compiled_value_processors_round134_20261016.json').read_text());descriptor=descriptors['compiled_value']
            head=dict(anchors=[32,33,34],weights=[1.,-1.,0.],offset=0.,success_token=32,failure_token=33,fold=-1)
            params=dict(max_new_tokens=1,temperature=1.,top_p=1.,top_k=-1,sampling_seed=2026106101)
            rows=await post(dict(input_ids=[context,context],sampling_params=[dict(params,custom_params=dict(value_head=head)),params],
                custom_logit_processor=[descriptor,None],return_logprob=True,logprob_start_len=-1,top_logprobs_num=[2,8]))
            custom=rows[0]['meta_info']['output_top_logprobs'][0];by_id={r[1]:r[0] for r in custom}
            assert set(by_id)=={32,33}
            normal_ids={r[1] for r in rows[1]['meta_info']['output_top_logprobs'][0]}
            assert normal_ids-{32,33}
            probability_error=abs(success_probability(by_id[32],by_id[33])-success_probability(*label_scores))
            assert probability_error<.05
            anchors=[32,33]+[1000+(199000*i)//255 for i in range(256)]
            rows=await post(dict(input_ids=context,sampling_params=dict(params,custom_params=dict(anchor_ids=anchors)),
                custom_logit_processor=descriptors['anchor_features'],return_logprob=True,logprob_start_len=-1,top_logprobs_num=len(anchors)))
            features={r[1]:r[0] for r in rows[0]['meta_info']['output_top_logprobs'][0]}
            assert set(features)==set(anchors)
            anchor_probability_error=abs(success_probability(features[32],features[33])-success_probability(*label_scores))
            assert anchor_probability_error<.05
        usage=[m for e in events if e['event']=='response' for m in e['usage']]
        return dict(passed=True,ordinary=ordinary,mixed_optional_token_lists_passed=True,custom_and_normal_requests_coexist=True,
            compiled_value_probability_error=probability_error,anchor_features_passed=True,anchor_probability_error=anchor_probability_error,extra_requests=3,
            extra_known_input_tokens=sum(m['prompt_tokens'] for m in usage),extra_known_output_tokens=sum(m['completion_tokens'] for m in usage))
    finally:
        with (ART/'remote147_patch_extra_checks_rpc_round134_20261016.jsonl').open('a') as stream:
            for event in events:stream.write(json.dumps(event)+'\n')
        release(claim['token'],'remote147_runtime_checks_finished')

def main():
    state=json.loads(STATE.read_text()) if STATE.exists() else None
    if state is None:
        old=api('GET','/api/v1/jobs/'+OLD);pod=next(p for p in old['Pods'] if p['Ip']=='109.22.128.147')
        assert old['Status']=='Running'
        node=pod['NodeName'];specs=old['JobSpecs'];assert len(specs)==1 and specs[0]['ResourceConfig']['GPU']=='8'
        specs[0]['AssignNodeSpec'].update(EnableAssignNode=True,NodeNames=node)
        settings=old['Settings'];settings['EnablePriorityPreemption']=False
        settings['Tags']=dict(CloneFromJobID=OLD,Purpose='prefix-value-patch-round134')
        body=dict(JobType=old['JobType'],DisplayName='qwen35-prefix-value-patched-round134',WorkspaceId=old['WorkspaceId'],ResourceId=old['ResourceId'],Priority=old['Priority'],
            JobSpecs=specs,Settings=settings,UserVpc=old['UserVpc'],UserCommand='bash /cpfs01/pnx/power_agent/scripts/launch_qwen35_remote147_patched_round134.sh')
        save(GATE,dict(old_job_stopped=False,old_job=OLD))
        save(ART/'remote147_replacement_request_round134_20261016.json',body)
        created=api('POST','/api/v1/jobs',body)
        state=dict(old_job=OLD,new_job=created['JobId'],node=node,phase='draining_current_actors',started_at=datetime.now(timezone.utc).isoformat())
        save(STATE,state)
        new=api('GET','/api/v1/jobs/'+state['new_job'])
        assert new['JobSpecs'][0]['AssignNodeSpec']['NodeNames']==node
        paused=json.loads(PAUSE.read_text());paused[REMOTE]=dict(at=state['started_at'],reason='Planned patch activation: finish current actors, replace service on the same assigned node, verify, then resume.');save(PAUSE,paused)
    state['pid']=os.getpid()
    while True:
        state['at']=datetime.now(timezone.utc).isoformat()
        if state['phase']=='draining_current_actors':
            live=[]
            for tag in ['qwen35_prefix_value_full_round128_20261016','qwen35_prefix_native_baseline_round129_20261016']:
                q=json.loads((ART/('tb21_queue_'+tag+'.json')).read_text())
                live.extend(r['name'] for r in q['rows'] if r['endpoint']==REMOTE and process_live(r.get('pid')))
            registry=json.loads((ART/'shared_endpoint_actor_reservations_20261011.json').read_text())
            claims=[r for r in registry['reservations'] if r['endpoint']=='109.22.128.147:18600' and process_live(r['owner_pid'])]
            auxiliary=json.loads((ART/'learned_prefix_value_features_prefill_round133_20261016/state.json').read_text())
            state.update(live_trial_workers=len(live),live_actor_slots=sum(r['slots'] for r in claims),auxiliary_phase=auxiliary['phase'])
            if not live and not claims and auxiliary['phase'] in ('complete','error'):
                state['phase']='waiting_old_job_stopped';save(STATE,state)
                stop_old_if_running()
        if state['phase']=='waiting_old_job_stopped':
            old=api('GET','/api/v1/jobs/'+OLD)
            if old['Status']=='Running':stop_old_if_running()
            if old['Status'] in ('Stopped','Failed','Succeeded'):
                state['phase']='warming_patched_service'
        if state['phase']=='warming_patched_service':
            new=api('GET','/api/v1/jobs/'+state['new_job'])
            assert new['Status'] not in ('Failed','Stopped')
            pods=new.get('Pods') or []
            if pods:
                assert pods[0]['NodeName']==state['node']
                if pods[0].get('Ip'):
                    assert pods[0]['Ip']=='109.22.128.147'
                    save(GATE,dict(old_job_stopped=True,old_job=OLD,new_job=state['new_job'],assigned_node_verified=True))
            info=get_server_info()
            if info and info.get('enable_custom_logit_processor'):
                assert info['tp_size']==8 and info['context_length']==262144 and info['model_path']=='/cpfs01/models/Qwen/Qwen3.5-35B-A3B'
                save(ART/'qwen35_remote147_patched_server_info_round134_20261016.json',info)
                state['proof']=asyncio.run(verify_runtime())
                state.update(phase='runtime_patch_verified_and_resumed',runtime_patch_loaded=True)
                paused=json.loads(PAUSE.read_text())
                learned_supervisor=ART/'learned_prefix_pipeline_round136_20261016.json'
                pipeline=json.loads(learned_supervisor.read_text()) if learned_supervisor.exists() else {}
                if process_live(pipeline.get('pid')):
                    paused[REMOTE]=dict(at=state['at'],reason='Verified service reserved for registered1189-prefix collection and24-run learned-value pilot; original267 resume after the pilot.')
                    state['legacy_admission_held_for_learned_pilot']=True
                else:paused.pop(REMOTE,None)
                save(PAUSE,paused)
                save(STATE,state);print(json.dumps(state),flush=True);return
        save(STATE,state);time.sleep(45)

if __name__=='__main__':
    try:main()
    except BaseException as error:
        state=json.loads(STATE.read_text()) if STATE.exists() else {}
        state.update(phase='activation_error_needs_review',error=dict(type=type(error).__name__,message=str(error)));save(STATE,state);raise
