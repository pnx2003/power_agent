"""Meaningful two-case fake-SDK proof of the real adapter; zero VM/model."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from scripts import single_tail_transport_once_adapter as adapter

ROOT=Path('/cpfs01/pnx/power_agent')


async def one_case(directory,error):
    directory.mkdir()
    archive=directory/'exact-public-image.tar.gz';archive.write_bytes(b'unchanged original archive test bytes')
    calls=[];loads=[]
    class SDK:
        def upload_file(self,local,remote,**kwargs):
            # Model the real SDK contract: fresh URL and freshly opened stream
            # on every invocation, no TLS verification override.
            with open(local,'rb')as f:
                position=f.tell();data=f.read(7 if not calls else -1)
            calls.append(dict(reissued_signed_url_sequence=len(calls)+1,stream_initial_position=position,read_bytes=len(data)))
            if len(calls)==1:return SimpleNamespace(success=False,error_message=error,bytes_sent=0,http_status=None,request_id_upload_url='offline-url-request1',request_id_sync=None)
            return SimpleNamespace(success=True,error_message=None,bytes_sent=archive.stat().st_size,http_status=200,request_id_upload_url='offline-url-request2',request_id_sync='offline-sync2')
    fs=SDK();original=fs.upload_file
    env=SimpleNamespace(_session=SimpleNamespace(file_system=fs),trial_paths=SimpleNamespace(trial_dir=directory))
    async def importer(env,image,record,**kwargs):
        transfer=await asyncio.to_thread(env._session.file_system.upload_file,record['archive'],'offline-remote',wait=True)
        if not transfer.success:raise RuntimeError('SDK native image cache upload failed: '+transfer.error_message)
        loads.append('load exact same image after successful PUT+sync')
        return dict(native_import_validated=True)
    result=None;failure=None
    with patch.object(adapter,'_base_import_native_image',importer):
        try:result=await adapter.import_native_image_once(env,'exact-original',dict(archive=str(archive)))
        except RuntimeError as e:failure=str(e)
    events=[json.loads(s)for s in (directory/'native-image-upload-attempts.jsonl').read_text().splitlines()]
    assert fs.upload_file==original
    assert all(c['stream_initial_position']==0 for c in calls)
    assert events[1]['reported_bytes_sent']==0 and events[1]['physical_bytes_sent'] is None
    return dict(calls=calls,loads=loads,result=result,failure=failure,events=events,original_SDK_method_restored=True)


async def main():
    with TemporaryDirectory()as folder:
        base=Path(folder)
        eof=await one_case(base/'exact_EOF',adapter.SAVED_UPLOAD_EOF)
        unrelated=await one_case(base/'unrelated','Upload failed with HTTP 403')
    assert len(eof['calls'])==2 and len(eof['loads'])==1 and eof['result']['native_import_validated']
    assert len(unrelated['calls'])==1 and not unrelated['loads'] and unrelated['failure']
    report=dict(passed=True,actual_adapter_source=adapter.__file__,exact_saved_EOF=eof,unrelated_failure=unrelated,model_calls=0,VM_calls=0,network_calls=0,
                proof_scope='Actual wrapper with fake SDK, not native-network availability or actual new source admission.')
    path=ROOT/'artifacts/single_tail_Q35_transport_once_offline_proof_round27_20261012.json'
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=True,path=str(path))))


if __name__=='__main__':asyncio.run(main())
