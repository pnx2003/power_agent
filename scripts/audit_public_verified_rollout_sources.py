"""Read-only remote Parquet metadata audit. Never downloads complete trajectory columns."""
import os, io, json, pathlib, urllib.request, collections, concurrent.futures
import pyarrow.parquet as pq
OUT=pathlib.Path('artifacts/verified_public_rollout_audit_round29_20261012')
class RangeFile(io.RawIOBase):
    def __init__(self,url):
        self.url=url;self.pos=0;self.bytes_read=0;self.requests=0
        req=urllib.request.Request(url,headers={'Range':'bytes=0-0'})
        with urllib.request.urlopen(req,timeout=60) as r:
            cr=r.headers.get('Content-Range','')
            if r.status!=206 or '/' not in cr:raise RuntimeError('Remote server did not honor byte range; no whole-file fallback')
            self.size=int(cr.split('/')[-1]);r.read(1)
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        if n==0:return b''
        start=self.pos;end=min(self.size,start+n)-1
        if end<start:return b''
        req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
        with urllib.request.urlopen(req,timeout=60) as r:
            if r.status!=206:raise RuntimeError('Byte range unavailable; refusing whole trajectory download')
            b=r.read(end-start+1)
        self.pos+=len(b);self.bytes_read+=len(b);self.requests+=1;return b
    def readinto(self,b):
        x=self.read(len(b));b[:len(x)]=x;return len(x)
def audit(k,repo,path):
    url=f'https://huggingface.co/datasets/{repo}/resolve/main/{path}'
    result={'repository':repo,'file':path,'url':url,'model_calls':0}
    try:
        f=RangeFile(url);p=pq.ParquetFile(f)
        result.update(rows=p.metadata.num_rows,schema=str(p.schema_arrow),remote_size=f.size)
        if repo=='SWE-Gym/OpenHands-Sampled-Trajectories':
            cols=['instance_id','run_id','resolved','test_result.report','test_result.test_output']
            rows=p.read(columns=cols).to_pylist();counts=collections.Counter();groups=collections.defaultdict(list);examples={}
            for r in rows:
                t=r.get('test_result') or {};report=t.get('report') or {};output=t.get('test_output');y=r.get('resolved')
                flags=[x for x in ('error_eval','failed_apply_patch','test_timeout','empty_generation') if report.get(x)]
                counts['raw_true' if y is True else 'raw_false' if y is False else 'raw_missing']+=1
                for x in flags:counts[x]+=1
                # Conservative verified-execution pool. Empty patch has valid benchmark failure semantics,
                # but is recorded separately since this strict subset specifically requires actual test output.
                valid=isinstance(y,bool) and report.get('resolved')==y and not flags and isinstance(output,str) and bool(output.strip())
                if valid:
                    counts['execution_evidence_true' if y else 'execution_evidence_false']+=1
                    groups[r['instance_id']].append(y)
                    examples.setdefault(str(y),{'instance_id':r['instance_id'],'run_id':r['run_id'],'report':report,'test_output_excerpt':output[:1000]})
                else:counts['excluded_or_nonexecution']+=1
            result.update(metadata_columns=cols,counts=dict(counts),independent_execution_tasks=len(groups),mixed_execution_task_count=sum(any(v) and not all(v) for v in groups.values()),run_ids=sorted(set(r['run_id'] for r in rows)),execution_examples=examples)
            (OUT/(k+'_label_metadata.jsonl')).write_text(''.join(json.dumps({'instance_id':r['instance_id'],'run_id':r['run_id'],'resolved':r['resolved'],'report':(r.get('test_result') or {}).get('report'),'test_output_present':bool((r.get('test_result') or {}).get('test_output'))})+'\n' for r in rows))
        result.update(actual_range_bytes=f.bytes_read,range_requests=f.requests)
    except Exception as e:result['error']=str(e)
    (OUT/(k+'_parquet_audit.json')).write_text(json.dumps(result,indent=2))
    print(k,json.dumps({x:y for x,y in result.items() if x not in ['schema','execution_examples']}),flush=True)
def main():
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(k,None)
    specs=[(f'swe_shard{i}','SWE-Gym/OpenHands-Sampled-Trajectories',f'data/train.raw-{i:05d}-of-00003.parquet') for i in range(3)]
    specs.append(('open_cold_shard0','open-thoughts/OpenThoughts-Agent-SFT-ColdStartForRL-10K','data/train-00000-of-00002.parquet'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:list(p.map(lambda v:audit(*v),specs))
if __name__=='__main__':main()
