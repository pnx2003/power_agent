from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from power_agent import skillsbench_package_prefetch_round320 as prefetch

class ResumeTests(unittest.TestCase):
    def test_interrupted_download_resumes_and_publishes_only_complete_file(self):
        calls=[]
        class Client:
            def __init__(self,*args,**kwargs):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def head(self,url):return httpx.Response(200,headers={'content-length':'8'},request=httpx.Request('HEAD',url))
        def curl(args,**kwargs):
            path=Path(args[args.index('--output')+1]);calls.append(args)
            if len(calls)==1:path.write_bytes(b'pack')
            else:
                self.assertEqual(path.read_bytes(),b'pack')
                path.write_bytes(b'package!')
        with tempfile.TemporaryDirectory() as root,patch.object(prefetch.httpx,'Client',Client),patch.object(prefetch.subprocess,'run',curl):
            url='http://security.ubuntu.com/ubuntu/pool/test.deb'
            self.assertTrue(prefetch.prefetch_complete(url,root))
            self.assertEqual((Path(root)/'security.ubuntu.com/ubuntu/pool/test.deb').read_bytes(),b'package!')
            self.assertEqual(len(calls),2)
            self.assertTrue(prefetch.prefetch_complete(url,root))
            self.assertEqual(len(calls),2)

if __name__=='__main__':unittest.main()
