"""Cache the task's original public PDF revisions once for all worker VMs."""
import concurrent.futures,json,os,re,time,threading
from pathlib import Path
import httpx
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen36_finish_repair_round526_20261106';PUBLIC=R/'artifacts/skillsbench_official_round312_20261019/public_downloads_round390'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
def main():
 source=Path('/cpfs01/pnx/skillsbench/tasks/organize-messy-files/environment/Dockerfile').read_text();urls=list(dict.fromkeys(re.findall(r'https://arxiv.org/pdf/[^\s]+',source)));assert len(urls)==100
 folder=D/'arxiv_papers';folder.mkdir(exist_ok=True);rows=[]
 def fetch(url):
  name=url.rsplit('/',1)[-1];p=folder/name
  if p.exists() and p.read_bytes().startswith(b'%PDF'):return dict(name=name,ready=True,bytes=p.stat().st_size)
  for attempt in range(3):
   try:
    target=url if attempt<2 else url.replace('https://arxiv.org/','https://export.arxiv.org/')
    with httpx.Client(trust_env=False,timeout=75,follow_redirects=True) as c:r=c.get(target);r.raise_for_status()
    assert r.content.startswith(b'%PDF'),'Expected original PDF response'
    temp=p.with_suffix('.partial');temp.write_bytes(r.content);temp.replace(p)
    return dict(name=name,ready=True,bytes=p.stat().st_size)
   except (httpx.HTTPError,AssertionError,OSError) as e:
    if attempt==2:return dict(name=name,ready=False,error=type(e).__name__)
    time.sleep(3)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for future in concurrent.futures.as_completed([pool.submit(fetch,url) for url in urls]):
   rows.append(future.result());tmp=D/'papers_cache.tmp';tmp.write_text(json.dumps(dict(at=time.time(),ready=sum(r['ready'] for r in rows),planned=100,rows=rows),indent=2));tmp.replace(D/'papers_cache_status.json')
 if not all(r['ready'] for r in rows):return
 dest=PUBLIC/'arxiv-papers526'
 if not dest.exists():dest.symlink_to(folder,target_is_directory=True)
 manifest=PUBLIC/'manifest.json';m=json.loads(manifest.read_text())
 for row in rows:m['arxiv-papers526/'+row['name']]='arxiv-papers526/'+row['name']
 tmp=manifest.with_name('manifest.papers526.tmp');tmp.write_text(json.dumps(m,indent=2));tmp.replace(manifest)
 (D/'papers_cache_ready.json').write_text(json.dumps(dict(at=time.time(),files=100,bytes=sum(r['bytes'] for r in rows),original_revisions=True)))
 print('All 100 original PDFs cached and published',flush=True)
if __name__=='__main__':main()
