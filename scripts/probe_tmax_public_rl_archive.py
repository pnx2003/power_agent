"""Read-only bounded public archive probe, no whole-archive fallback."""
import os,io,json,pathlib,urllib.request,ctypes,ctypes.util,tarfile,concurrent.futures,csv
OUT=pathlib.Path('artifacts/verified_public_rollout_audit_round29_20261012')
FRAG=os.environ.get('TMAX_PUBLIC_PROBE_FRAGMENT','swerl_qwen35_9b_fp32lm_dppo_g32__42__1779647982')
class ZBuf(ctypes.Structure):_fields_=[('src',ctypes.c_void_p),('size',ctypes.c_size_t),('pos',ctypes.c_size_t)]
def decompress_prefix(b,max_output=24*1024*1024):
 lib=ctypes.CDLL(ctypes.util.find_library('zstd'));lib.ZSTD_createDStream.restype=ctypes.c_void_p;lib.ZSTD_initDStream.argtypes=[ctypes.c_void_p];lib.ZSTD_decompressStream.argtypes=[ctypes.c_void_p,ctypes.POINTER(ZBuf),ctypes.POINTER(ZBuf)];lib.ZSTD_decompressStream.restype=ctypes.c_size_t;lib.ZSTD_isError.argtypes=[ctypes.c_size_t];lib.ZSTD_freeDStream.argtypes=[ctypes.c_void_p]
 ctx=lib.ZSTD_createDStream();lib.ZSTD_initDStream(ctx);src=ctypes.create_string_buffer(b);inp=ZBuf(ctypes.cast(src,ctypes.c_void_p),len(b),0);out=[];n=0
 try:
  while inp.pos<inp.size and n<max_output:
   buf=ctypes.create_string_buffer(min(1024*1024,max_output-n));ob=ZBuf(ctypes.cast(buf,ctypes.c_void_p),len(buf),0);old=inp.pos;ret=lib.ZSTD_decompressStream(ctx,ctypes.byref(ob),ctypes.byref(inp))
   if lib.ZSTD_isError(ret):raise RuntimeError('zstd error')
   out.append(buf.raw[:ob.pos]);n+=ob.pos
   if inp.pos==old and ob.pos==0:break
 finally:lib.ZSTD_freeDStream(ctx)
 return b''.join(out)
def probe(kind):
 path=f'rollouts/archives/{FRAG}/{kind}/{kind}.tar.zst.part-000';url=f'https://huggingface.co/allenai/tmax-9b/resolve/main/{path}';limit=2*1024*1024;record={'url':url,'maximum_compressed_prefix_bytes':limit,'no_whole_archive_download':True}
 try:
  req=urllib.request.Request(url,headers={'Range':f'bytes=0-{limit-1}'})
  with urllib.request.urlopen(req,timeout=60) as r:
   if r.status!=206 and kind!='metadata':raise RuntimeError('Server ignored byte range; refusing archive download')
   b=r.read(limit);record.update(compressed_bytes_read=len(b),http_status=r.status)
  d=decompress_prefix(b);record['decompressed_prefix_bytes']=len(d)
  with tarfile.open(fileobj=io.BytesIO(d),mode='r|') as tar:
   for member in tar:
    if not member.isfile():continue
    record['first_member_name']=member.name;record['first_member_source_size']=member.size
    stream=tar.extractfile(member);lines=[]
    for i in range(32):
     line=stream.readline(2*1024*1024)
     if not line:break
     try:lines.append(json.loads(line))
     except Exception as e:record['line_parse_error']=str(e);break
    (OUT/((kind+'_later_fragment' if FRAG.endswith('1779685677') else kind)+'_first_rows.json')).write_text(json.dumps(lines,indent=2))
    record['sample_rows']=len(lines);record['row_schema']=[{k:(f'list[{len(v)}]' if isinstance(v,list) else 'dict:'+','.join(list(v)[:20]) if isinstance(v,dict) else type(v).__name__) for k,v in x.items()} for x in lines]
    break
 except Exception as e:record['error']=str(e)
 (OUT/((kind+'_later_fragment' if FRAG.endswith('1779685677') else kind)+'_bounded_probe.json')).write_text(json.dumps(record,indent=2));print(kind,json.dumps(record),flush=True)
def main():
 for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(k,None)
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as p:list(p.map(probe,(['metadata','rollouts'] if FRAG.endswith('1779685677') else ['metadata','rollouts','training_logprobs'])))
if __name__=='__main__':main()
