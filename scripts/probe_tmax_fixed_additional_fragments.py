"""Freeze first chronological nonempty unseen fragment list, then bounded read only."""
import os,json,pathlib,io,tarfile,urllib.request,concurrent.futures
from scripts.probe_tmax_public_rl_archive import decompress_prefix
OUT=pathlib.Path('artifacts/verified_public_rollout_audit_round29_20261012')
FRAGMENTS=['swerl_qwen35_9b_fp32lm_dppo_g32__42__1779689077','swerl_qwen35_9b_fp32lm_dppo_g32__42__1779775702','swerl_qwen35_9b_fp32lm_dppo_g32__42__1779806883','swerl_qwen35_9b_fp32lm_dppo_g32__42__1779819805']
def one(frag):
 d=OUT/'fixed_additional_fragments'/frag;d.mkdir(parents=True,exist_ok=True);report={'fragment':frag,'selection_rule':'all remaining chronological nonempty rollout fragments, first2MiB, independent of rewards','maximum_bytes':2097152}
 for kind in ['metadata','rollouts']:
  url=f'https://huggingface.co/allenai/tmax-9b/resolve/main/rollouts/archives/{frag}/{kind}/{kind}.tar.zst.part-000';rpt={'url':url}
  try:
   req=urllib.request.Request(url,headers={'Range':'bytes=0-2097151'})
   with urllib.request.urlopen(req,timeout=60) as r:
    if r.status!=206:raise RuntimeError('No byte range; refusing whole archive download')
    b=r.read(2097152)
   rpt['compressed_bytes']=len(b);expanded=decompress_prefix(b);rpt['decompressed_prefix_bytes']=len(expanded)
   rows=[]
   with tarfile.open(fileobj=io.BytesIO(expanded),mode='r|') as tar:
    for member in tar:
     if not member.isfile():continue
     rpt['first_member_source_size']=member.size;rpt['first_member_name']=member.name;fp=tar.extractfile(member)
     for i in range(32 if kind=='rollouts' else 1):
      line=fp.readline(2097152)
      if not line:break
      try:x=json.loads(line)
      except json.JSONDecodeError:rpt['next_row_truncated_by_bound']=True;break
      x.pop('git_commit',None);rows.append(x)
     break
   (d/(kind+'_first_rows.json')).write_text(json.dumps(rows,indent=2));rpt['actual_rows']=len(rows)
  except Exception as e:rpt['error_type']=type(e).__name__;rpt['error']=str(e)
  report[kind]=rpt
 (d/'read_receipt.json').write_text(json.dumps(report,indent=2));print(frag,{k:v.get('actual_rows') for k,v in report.items() if isinstance(v,dict)},flush=True)
def main():
 for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(k,None)
 freeze={'fragment_list':FRAGMENTS,'rollout_bytes_maximum':8388608,'metadata_per_fragment_maximum_actual_expected_bytes':350,'selection_before_new_fragment_labels':True,'excluded_fragment_reason':{'1779805183':'public manifest contains zero rollout files'},'no_encode_fit_actor':True}
 path=OUT/'fixed_additional_fragments_protocol.json';assert not path.exists(),'Do not repeat fixed download';path.write_text(json.dumps(freeze,indent=2))
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:list(p.map(one,FRAGMENTS))
if __name__=='__main__':main()
