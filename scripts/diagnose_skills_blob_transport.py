"""Probe public manifest/blob transport without printing anonymous tokens or URLs."""
from scripts.diagnose_live_skills_pulls import AgentBay,ROOT,alive
import concurrent.futures
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shlex

REMOTE='''
import json,time,urllib.request,urllib.error,urllib.parse
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
out={}
try:
 scope=urllib.parse.urlencode(dict(service='ghcr.io',scope='repository:pnx2003/skillsbench:pull'))
 token=json.load(opener.open('https://ghcr.io/token?'+scope,timeout=15))['token']
 headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.oci.image.index.v1+json,application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json,application/vnd.docker.distribution.manifest.list.v2+json'}
 def manifest(tag):
  return json.load(opener.open(urllib.request.Request('https://ghcr.io/v2/pnx2003/skillsbench/manifests/'+tag,headers=headers),timeout=15))
 m=manifest(TAG)
 if 'manifests' in m:
  entry=next(e for e in m['manifests'] if e.get('platform',{}).get('architecture')=='amd64' and e.get('platform',{}).get('os')=='linux')
  m=manifest(entry['digest'])
 layers=m['layers'];out.update(manifest_ok=True,layer_count=len(layers),total_compressed_bytes=sum(e['size'] for e in layers))
 layer=max(layers,key=lambda e:e['size']);out['largest_compressed_layer_bytes']=layer['size']
 url='https://ghcr.io/v2/pnx2003/skillsbench/blobs/'+layer['digest']
 started=time.monotonic()
 try:
  response=opener.open(urllib.request.Request(url,headers={**headers,'Range':'bytes=0-65535'}),timeout=15)
 except urllib.error.HTTPError as error:
  if error.code not in (301,302,303,307,308):raise
  target=error.headers['Location'];out['blob_redirect_host']=urllib.parse.urlsplit(target).hostname
  response=opener.open(urllib.request.Request(target,headers={'Range':'bytes=0-65535'}),timeout=15)
 data=response.read(65536);out.update(blob_http_status=response.status,sample_bytes=len(data),sample_seconds=time.monotonic()-started)
 response.close()
except urllib.error.HTTPError as error:out.update(error_type=type(error).__name__,http_status=error.code)
except Exception as error:out.update(error_type=type(error).__name__)
print(json.dumps(out))
'''


def inspect(cell):
    sessions=re.findall(r'\[agentbay\] session=(\S+)',Path(cell['log']).read_text(errors='replace'))
    lookup=AgentBay().get(sessions[-1]);out=dict(task=cell['task'],vm_lookup_success=bool(lookup.success))
    if lookup.success:
        session=lookup.session;session.link_url='';session.token=''
        source='TAG='+repr(cell['task']+'-v1.1')+'\n'+REMOTE
        result=session.command.execute_command('python3 -c '+shlex.quote(source),timeout_ms=60000)
        out['command_success']=bool(result.success)
        if result.success:out['transport']=json.loads(result.output)
    return out


def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cells=[c for c in m['cells'] if alive(c.get('pid')) and c['task'] in ['crystallographic-wyckoff-position-analysis','debug-trl-grpo']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(inspect,cells))
    out=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,read_only=True,mutated_live_jobs=False,
        scope='Anonymous public manifest plus65KB range request; does not measure full-image throughput or establish a Docker daemon cause.')
    path=ROOT/'artifacts/skills_blob_transport_diagnosis_20261011.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':main()
