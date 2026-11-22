import tempfile
from contextlib import nullcontext
import unittest
from pathlib import Path
from unittest.mock import patch
import httpx
from scripts import skillsbench_download_proxy_round320 as proxy
from power_agent import experiment_priority_round376 as priority
from power_agent import skills_vm_pool_round376 as vm_pool

class RecoveryTests(unittest.TestCase):
    def test_expired_apt_index_is_refreshed_and_fresh_index_is_reused(self):
        calls=[]
        class Response:
            headers={'content-length':'3'}
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def raise_for_status(self):pass
            def iter_bytes(self):yield b'new'
        class Client:
            def __init__(self,*args,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def stream(self,*args):calls.append(args);return Response()
        with tempfile.TemporaryDirectory() as d,patch.object(proxy,'CACHE',Path(d)),patch.object(proxy.httpx,'Client',Client),patch.object(proxy,'event'):
            url='http://deb.debian.org/debian/dists/trixie/InRelease'
            path=Path(d)/'deb.debian.org/debian/dists/trixie/InRelease';path.parent.mkdir(parents=True);path.write_bytes(b'old')
            with patch.object(proxy.time,'time',return_value=path.stat().st_mtime+301):
                self.assertEqual(proxy.fetch_package(url,max_age=300).read_bytes(),b'new')
            self.assertEqual(proxy.fetch_package(url,max_age=300).read_bytes(),b'new')
            self.assertEqual(len(calls),1)

    def test_absent_optional_apt_index_does_not_spend_nine_retries(self):
        response=httpx.Response(404,request=httpx.Request('GET','https://deb.debian.org/missing'))
        class Client:
            def __init__(self,*args,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def stream(self,*args):return nullcontext(response)
        with tempfile.TemporaryDirectory() as d,patch.object(proxy,'CACHE',Path(d)),patch.object(proxy.httpx,'Client',Client),patch.object(proxy.time,'sleep') as sleep:
            with self.assertRaises(httpx.HTTPStatusError):proxy.fetch_package('http://deb.debian.org/missing')
            sleep.assert_not_called()

    def test_reused_control_stays_deferred_after_primary_completes(self):
        with tempfile.TemporaryDirectory() as d:
            reuse=Path(d)/'reuse.json';reuse.write_text('{"reuse_only_policies":["fixed_base","fixed_explore"]}')
            with patch.object(priority,'REUSE_ONLY',reuse),patch.object(priority,'primary_pending',return_value=False):
                self.assertTrue(priority.defer('fixed_base'))
                self.assertTrue(priority.defer('fixed_explore'))
                self.assertFalse(priority.defer('typed_adaptive_stall'))

    def test_idle_vm_cannot_be_offered_twice_after_same_cohort_claims_it(self):
        with tempfile.TemporaryDirectory() as d,patch.object(vm_pool,'POOL',Path(d)/'pool.json'):
            vm_pool.offer('session','primary',once=True)
            self.assertEqual(vm_pool.claim('primary'),'session')
            vm_pool.offer('session','primary',once=True)
            self.assertIsNone(vm_pool.claim('primary'))
