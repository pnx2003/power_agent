"""Refresh selected results, complete physical costs and the portable manuscript."""
import fcntl,json,os,subprocess,sys,time,zipfile
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');P=R/'paper/feedback_conditioned_sampling';D=R/'artifacts/qwen35_paper_completion_round552_20261108'
with (P/'review/window501_refresh.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
 for script in ['collect_results.py','collect_runtime.py','collect_trace_costs.py','collect_baseline_trace_costs.py','collect_uncertainty.py','centralize_paths.py','render_assets.py']:
  subprocess.run([sys.executable,str(P/'scripts'/script)],cwd=R,env=env,check=True,stdout=subprocess.DEVNULL)
 subprocess.run(['bash',str(P/'build.sh')],cwd=R,env=env,check=True)
 sys.path.insert(0,str(P/'tools/pdf_runtime'));import pymupdf
 pdf=pymupdf.open(P/'main.pdf');text='\n'.join(page.get_text() for page in pdf);assert '??' not in text
 portrait=P/'acting_with_sampling_portrait.pdf'
 if portrait.exists():portrait.unlink()
 pdf.set_pagelayout('SinglePage');pdf.set_pagemode('UseNone');pdf.save(portrait,garbage=4,deflate=True);(P/'review/manuscript_text.txt').write_text(text)
 snapshot=json.loads((P/'data/results_snapshot.json').read_text());rows=[json.loads(l) for l in (P/'data/task_results.jsonl').open()];keys=[(x['model'],x['benchmark'],x['method'],x['task']) for x in rows];assert len(keys)==len(set(keys))
 v=json.loads((P/'review/verification.json').read_text());v.update(at=time.time(),complete_cells=len(snapshot['cells']),pending_cells=len(snapshot['pending']),task_records=len(rows),pdf_pages=len(pdf),unresolved_references=0,maximum_missing_units=5,complete_baseline_cost_coverage=[k for k,v in json.loads((P/'data/baseline_trace_costs.json').read_text()).items() if v['verified']],missing_as_failure_cells=sum(bool(x['missing_as_failure_n']) for x in snapshot['cells'].values()),missing_as_failure_records=sum(bool(x.get('missing_as_failure')) for x in rows));(P/'review/verification.json').write_text(json.dumps(v,indent=2))
 with zipfile.ZipFile(P/'acting_with_sampling_source.zip','w',zipfile.ZIP_DEFLATED) as z:
  for pattern in ['main.tex','main.bbl','*.sty','references.bib','numbers.tex','build.sh','README.txt','review/verification.json']:
   for p in P.glob(pattern):z.write(p,p.relative_to(P))
  for folder in ['sections','tables','figures','data','scripts']:
   for p in (P/folder).rglob('*'):
    if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':z.write(p,p.relative_to(P))
 with zipfile.ZipFile(P/'acting_with_sampling_source.zip') as z:assert z.testzip() is None
 (D/'paper_refresh.json').write_text(json.dumps(dict(at=time.time(),complete_cells=len(snapshot['cells']),pending_cells=len(snapshot['pending']),pages=len(pdf),cost_methods=v['complete_baseline_cost_coverage']),indent=2))
 print('Paper PDF and source refreshed and verified',flush=True)
