"""One original instruction-only memory extraction per preselected next8 task."""
import asyncio
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import acquire, release

OUT = ROOT/'artifacts/tmax_independent_next8_original_guides_round27_20261012'
ENDPOINT = 'http://109.22.128.148:18600'


def utc():
    return datetime.now(timezone.utc).isoformat()


async def main():
    for name in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(name, None)
    if OUT.exists():
        raise RuntimeError('Once compiler directory exists; no automatic retry or replay')
    source = json.loads((ROOT/'artifacts/tmax_independent_next8_source_round27_20261012.json').read_text())
    tasks = Path(source['task_root'])
    assert sorted(p.parent.name for p in tasks.glob('*/instruction.md')) == source['names']
    reservation = acquire(ENDPOINT, 4, 'next8-original-guide-compiler-round27', 'offline-guide-compilation')
    if reservation is None:
        raise RuntimeError('Four shared endpoint slots unavailable; no requests sent')
    OUT.mkdir()
    receipt = dict(pid=os.getpid(),started_at=utc(),phase='checking_original_endpoint',
        reservation=reservation,endpoint=ENDPOINT,task_names=source['names'],
        instruction_only=True,actor_calls=0,VM_calls=0,maximum_compiler_calls=8,
        per_call_output_limit=2048,concurrency=4,six_proxy_variables_unset=True,
        retry_empty=False,automatic_retry=False,shared_guide_for_future_arms=True)
    def persist():
        (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    persist()
    try:
        import httpx
        async with httpx.AsyncClient(trust_env=False,timeout=20) as client:
            response = await client.get(ENDPOINT+'/v1/models')
            response.raise_for_status()
            receipt['actual_endpoint_models'] = response.json()
        source_file = ROOT/'scripts/compile_training_experiences.py'
        frozen = OUT/'compile_training_experiences.py'
        shutil.copyfile(source_file, frozen)
        for name in ('reference_index.json','supplemental_reference_index.json'):
            shutil.copyfile(ROOT/'data/terminal_training_trajectories_20261005'/name, OUT/name)
        spec = importlib.util.spec_from_file_location('original_next8_compiler',frozen)
        compiler = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(compiler)
        compiler.DATA = OUT
        compiler.TASKS = tasks
        compiler.OUTPUT = OUT/'compiled_experiences.json'
        original_client = httpx.AsyncClient
        class JournalClient(original_client):
            async def post(self,url,**kwargs):
                call_id = len(receipt.setdefault('requests',[]))+1
                request = kwargs['json']
                row = dict(call_id=call_id,at=utc(),sampling_seed=request['sampling_params']['sampling_seed'],
                    input_token_ids_count=len(request['input_ids']),phase='request_started')
                receipt['requests'].append(row)
                persist()
                try:
                    reply = await super().post(url,**kwargs)
                    reply.raise_for_status()
                    result = reply.json()
                    meta = result.get('meta_info',{})
                    row.update(phase='response_retained',finished_at=utc(),
                        reported_usage={key:meta.get(key) for key in ('prompt_tokens','completion_tokens','cached_tokens')},
                        usage_complete=all(isinstance(meta.get(key),int) for key in ('prompt_tokens','completion_tokens','cached_tokens')),
                        finish_reason=meta.get('finish_reason'))
                    (OUT/f'native_response_{call_id}.json').write_text(json.dumps(result,ensure_ascii=False)+'\n')
                    persist()
                    return reply
                except Exception as error:
                    row.update(phase='request_failed_no_retry',error=type(error).__name__+': '+str(error),finished_at=utc())
                    persist()
                    raise
        # The original prompt, retrieval, rendering, quote validation, seed and
        # output cap stay byte-identical; this client adds actual usage evidence.
        compiler.httpx = SimpleNamespace(AsyncClient=JournalClient)
        async def settled_gather(*calls):
            results = await asyncio.gather(*calls,return_exceptions=True)
            errors = [r for r in results if isinstance(r,BaseException)]
            if errors:
                raise errors[0]
            return results
        compiler.asyncio = SimpleNamespace(Semaphore=asyncio.Semaphore,gather=settled_gather)
        receipt['phase'] = 'compiling_original_instruction_only_guides'
        persist()
        await compiler.compile_all(SimpleNamespace(hosts=[148],concurrency_per_host=4,retry_empty=False))
        completed = {r['task']:r for r in json.loads(compiler.OUTPUT.read_text())['records']}
        for task in source['names']:
            if task not in completed:
                completed[task] = dict(task=task,instruction=(tasks/task/'instruction.md').read_text(),guide='',
                    references=[],grounded_lessons=[],transfer_confidence='low',
                    extraction_schema='conditional_lessons_v2',
                    empty_guide_reason='Once original extraction yielded no validated complete lesson object; no retry')
        compiler.save(completed)
        # Legacy compiler defaults are not authoritative billing. Keep missing
        # native fields null and use this journal for the eight-call total.
        for record in completed.values():
            index=source['names'].index(record['task'])
            observed=next(r for r in receipt['requests'] if r['sampling_seed']==20261077+index)
            record['usage']=observed.get('reported_usage')
        compiler.save(completed)
        receipt.update(phase='completed',finished_at=utc(),records=len(completed),
            nonempty_guides=sum(bool(r['guide']) for r in completed.values()),
            complete_reported_usage=all(r.get('usage_complete') for r in receipt['requests']))
        assert len(receipt['requests']) == 8 and len(completed) == 8
        persist()
    except Exception as error:
        receipt.update(phase='failed_no_automatic_retry',finished_at=utc(),error=type(error).__name__+': '+str(error))
        persist()
        raise
    finally:
        release(reservation['token'],reason='once_original_guide_compiler_terminal')


if __name__ == '__main__':
    asyncio.run(main())
