"""Resolve original metadata revision in memory; do not persist revision identifiers."""
import os,json,urllib.request,io,tarfile,pathlib,base64,concurrent.futures
from scripts.probe_tmax_public_rl_archive import decompress_prefix,FRAG
OUT=pathlib.Path('artifacts/verified_public_rollout_audit_round29_20261012')
def main():
 for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(k,None)
 url=f'https://huggingface.co/allenai/tmax-9b/resolve/main/rollouts/archives/{FRAG}/metadata/metadata.tar.zst.part-000'
 with urllib.request.urlopen(url,timeout=45) as r:b=r.read(1024)
 with tarfile.open(fileobj=io.BytesIO(decompress_prefix(b))) as t:
  m=next(x for x in t if x.isfile());meta=json.load(t.extractfile(m))
 ref=meta['git_commit'];result={'metadata_revision_available':bool(ref),'metadata_compressed_bytes':len(b),'source_revision_identifiers_not_persisted':True,'sources':{}}
 specs=['open_instruct/rl_utils.py','open_instruct/vllm_utils.py','open_instruct/grpo_utils.py','open_instruct/environments/swerl_vanillux_sandbox.py','scripts/tmax/RL/qwen35_9b.sh']
 def f(path):
  k=path.replace('/','_');url=f'https://api.github.com/repos/hamishivi/tmax/contents/training/open-instruct/{path}?ref={ref}'
  try:
   with urllib.request.urlopen(url,timeout=45) as r:d=json.load(r)
   b=base64.b64decode(d['content']);(OUT/('archived_'+k)).write_bytes(b);return path,{'available':True,'bytes':len(b),'local_path':str(OUT/('archived_'+k))}
  except Exception as e:return path,{'available':False,'error_type':type(e).__name__,'http_status':getattr(e,'code',None)}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:
  for k,v in p.map(f,specs):result['sources'][k]=v
 (OUT/'archived_source_revision_probe.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
