"""Meaningful synthetic old/new join and local socket probe; no models/fit."""
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path
import socketserver
import tempfile
import threading

from scripts.prepare_verified_RL_preact4_round31 import prepare_data
from scripts.serve_frozen_preact4_potential_round31 import request_sections
from scripts.frozen_preact4_potential_client_round31 import async_request_preact4_score
from scripts.tmax_fourth_preaction_public_renderer_round31 import input_ids

OUT=Path('/cpfs01/pnx/power_agent/artifacts/independent_fourth_preaction_plan_round31_20261012')


def write(path,value):path.write_text(json.dumps(value)+'\n')


def main():
    results=[]
    with tempfile.TemporaryDirectory(prefix='preact4-cpu-only-')as directory:
        base=Path(directory);packet=base/'packet';old=base/'old';out=base/'prepare'
        packet.mkdir();old.mkdir();out.mkdir();(packet/'fragment').mkdir();(old/'fragment').mkdir()
        source_id=lambda index:dict(fragment='fragment',member='rollouts.jsonl',record_index=index,
            task_ids=['devtask'if index==0 else'newtask'],step=7)
        head='<think>actual reasoning4</think><tool_call><function=bash><parameter=command>echo actual4</parameter></function></tool_call>'
        history=[dict(assistant_raw='actual assistant'+str(i),feedback_raw='actual public'+str(i))for i in range(3)]
        public=[dict(source_id(i),instruction='old instruction'if i==0 else'new instruction',
                     earlier_public_turns=history,latest_action_raw=head,available=True,
                     reward='FORBIDDEN_FUTURE4',fourth_feedback='FORBIDDEN_FEEDBACK4')for i in range(3)]
        metadata=[dict(source_id(i),normalized_public_instruction=r['instruction'])for i,r in enumerate(public)]
        for name,rows in [('old_dev_public_preact4.jsonl',public[:1]),('old_dev_preact4_metadata.jsonl',metadata[:1])]:
            (packet/name).write_text(''.join(json.dumps(r)+'\n'for r in rows))
        for name,rows in [('public_preact4_new.jsonl',public[1:]),('row_metadata_new.jsonl',metadata[1:])]:
            (packet/'fragment'/name).write_text(''.join(json.dumps(r)+'\n'for r in rows))
        labels=[dict(source_id(i),valid_for_verified_binary_auxiliary=i!=2,label=[1,0,None][i],
                     raw_reward=0 if i==2 else[1,0][i],reasons=['nonterminal']if i==2 else[])for i in range(3)]
        (old/'fragment/labels_separate.jsonl').write_text(json.dumps(labels[0])+'\n')
        (packet/'fragment/labels_new_separate.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in labels[1:]))
        write(packet/'launch_status.json',dict(stage='terminal'))
        write(packet/'protocol.json',dict(fragment_list=['fragment'],old_dev_source=str(old)))
        write(packet/'split_metadata.json',dict(master_seed=2026103101,split_labels_read=False,
            task_mapping={'devtask':dict(split='train',canonical_group='devtask',contains_old_R30_dev_alias=True),
                          'newtask':dict(split='validation',canonical_group='newtask',contains_old_R30_dev_alias=False)}))
        write(out/'protocol.json',dict(packet=str(packet),split_registration=dict(old_dev_task_universe=['devtask'],
            quarantine=dict(already_seen_R29_teacher_task_ids=[]))))
        prepare_data(out)
        features=[json.loads(s)for s in(out/'public_features.jsonl').read_text().splitlines()]
        targets=[json.loads(s)for s in(out/'labels_separate.jsonl').read_text().splitlines()]
        assert len(features)==3 and [r['split']for r in features]==['train','validation','validation']
        assert [r['label']for r in targets]==[1,0,None]
        rendered=''.join(json.dumps(r['sections'])for r in features)
        assert 'FORBIDDEN_'not in rendered
        assert len({(r['fragment'],r['member'],r['record_index'])for r in features})==3
        results.append('actual_prepare_data_oldnew_rowjoin_NULL_and_feature_isolation')

        class CharacterTokenizer:
            def encode(self,text,add_special_tokens=False):return list(map(ord,text))
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                payload=json.loads(self.rfile.readline());rendered=request_sections(payload)
                tokenized=[input_ids(CharacterTokenizer(),r)[0]for r in rendered]
                assert all(len(r)<=8192 for r in tokenized)
                # Deterministic injected fixture scores, not labels or a model.
                self.wfile.write((json.dumps(dict(potentials=[0.,.02],secondary_minus_primary=.02,
                    returned_tokens=0,encoder_seconds=0.,GPU_encoder_kernel_seconds=0.,
                    fixture_only=True,rendered_sections_count=len(rendered)))+'\n').encode())
        socket_path=base/'fake-no-model.sock'
        with socketserver.UnixStreamServer(str(socket_path),Handler)as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            payload=dict(instruction='real fixture instruction',public_history_for_renderer=history,
                candidates=[dict(canonical_head=dict(reasoning_content='actualr',content='actuala',tool_calls=[])),
                            dict(canonical_head=dict(reasoning_content='actualr2',content='actualb',tool_calls=[]))],
                request_id='synthetic-wire')
            result=asyncio.run(async_request_preact4_score(payload,str(socket_path),timeout=3))
            assert result['potentials']==[0.,.02]and result['returned_tokens']==0
            assert result['client_elapsed_seconds']>=0 and result['fixture_only']is True
            server.shutdown();thread.join()
        results.append('actual_unixsocket_stdlib_async_client_with_fake_service_no_model')
        try:request_sections(dict(payload,fourth_feedback='future4'))
        except ValueError:results.append('wire_rejects_extra_fourthfeedback')
        else:raise AssertionError('Fourth feedback was accepted by wire')
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,checks=results,
        synthetic_fixture_data_only=True,real_new_validation_labels_read=False,
        encoder_GPU_fit_download_actor_API_VM_calls=0,production_services_changed=False)
    (OUT/'preparation_and_wire_cpu_probe.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
