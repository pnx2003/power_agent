"""Failures seen in real SkillsBench runs: context reservation and partial packages."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from scripts import clawarena_paired_proxy_round307 as core
from scripts import skillsbench_download_proxy_round320 as proxy

class ContextBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_long_history_leaves_space_for_output_in_both_arms(self):
        class Tokenizer:
            def apply_chat_template(self,*args,**kwargs):return [1]*225652
            def decode(self,*args,**kwargs):return 'done'
        class Parser:
            def __init__(self,*args,**kwargs):pass
            def parse_non_stream(self,text):return '',text
        for arm in ('base','thought05'):
            calls=[]
            async def physical(client,path,payload,audit):
                calls.append(payload)
                self.assertLessEqual(len(payload['input_ids'])+payload['sampling_params']['max_new_tokens'],262144)
                return dict(meta_info=dict(output_token_logprobs=[[0,core.EOS[0],None]],finish_reason=dict(type='stop')))
            with patch.object(core,'TOKENIZER',Tokenizer()),patch.object(core,'ReasoningParser',Parser),patch.object(core,'physical',physical),patch.object(core,'emit'):
                await core.manager(None,dict(messages=[dict(role='user',content='test')],max_completion_tokens=65536),arm,dict(scenario='context-test'))
            self.assertEqual(len(calls),1)
            if arm=='base':self.assertEqual(calls[0]['sampling_params']['max_new_tokens'],36491)

class PackageRetryTests(unittest.TestCase):
    def test_registry_token_uses_server_expiry(self):
        requests=[]
        class Client:
            def __init__(self,*args,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def get(self,*args,**kwargs):
                requests.append(kwargs)
                return httpx.Response(200,json={'token':'token-'+str(len(requests)),'expires_in':300},request=httpx.Request('GET','https://auth.docker.io/token'))
        with patch.object(proxy,'REGISTRY_TOKENS',{}),patch.object(proxy.httpx,'Client',Client),patch.object(proxy.time,'time',return_value=1000) as clock:
            self.assertEqual(proxy.registry_token('library/ubuntu'),'token-1')
            clock.return_value=1200
            self.assertEqual(proxy.registry_token('library/ubuntu'),'token-1')
            clock.return_value=1280
            self.assertEqual(proxy.registry_token('library/ubuntu'),'token-2')

    def test_truncated_package_is_retried_and_only_complete_copy_is_cached(self):
        attempts=[]
        class Response:
            headers={'content-length':'8'}
            def raise_for_status(self):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def iter_bytes(self):
                yield b'pack'
                if len(attempts)==1:raise httpx.RemoteProtocolError('peer closed before complete body')
                yield b'age!'
        class Client:
            def __init__(self,*args,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def stream(self,method,url):attempts.append(url);return Response()
        with tempfile.TemporaryDirectory() as directory,patch.object(proxy,'CACHE',Path(directory)),patch.object(proxy.httpx,'Client',Client),patch.object(proxy.time,'sleep'),patch.object(proxy,'event'):
            url='http://archive.ubuntu.com/ubuntu/pool/test.deb'
            path=proxy.fetch_package(url)
            self.assertEqual(path.read_bytes(),b'package!')
            self.assertEqual(len(attempts),2)
            self.assertEqual(proxy.fetch_package(url),path)
            self.assertEqual(len(attempts),2)
            self.assertFalse(path.with_name(path.name+'.partial').exists())

if __name__=='__main__':unittest.main()
