"""Ready model services for the resumed experiments, with short health caching."""
import os,time,urllib.request
from concurrent.futures import ThreadPoolExecutor

_cache={}
_opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def ready_backends(job):
    endpoints=job.get('endpoints',[job['endpoint']]);now=time.monotonic();key=tuple(endpoints)
    if key in _cache and now-_cache[key][0]<5:return _cache[key][1]
    def probe(endpoint):
        headers={}
        if '109.22.128.145:8000' in endpoint:headers['Authorization']='Bearer '+os.environ['GLM145_API_KEY']
        try:
            with _opener.open(urllib.request.Request(endpoint+'/health',headers=headers),timeout=2) as response:
                return endpoint if response.status==200 else None
        except OSError:return None
    with ThreadPoolExecutor(max_workers=min(8,len(endpoints))) as pool:
        ready=[value for value in pool.map(probe,endpoints) if value is not None]
    _cache[key]=(time.monotonic(),ready);return ready
