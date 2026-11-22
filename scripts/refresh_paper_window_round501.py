"""Refresh full-roster result tables and portable manuscript after the window."""
import json,os,subprocess,sys,zipfile
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');P=R/'paper/feedback_conditioned_sampling';D=R/'artifacts/experiment_window_round501_20261102';env=dict(os.environ)
for k in list(env):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(k)
with (P/'review/window501_refresh.lock').open('a') as lock:
 import fcntl
 fcntl.flock(lock,fcntl.LOCK_EX)
 for n in ['collect_results.py','collect_runtime.py','collect_trace_costs.py','render_assets.py']:
  subprocess.run([sys.executable,str(P/'scripts'/n)],cwd=P,env=env,check=True)
 subprocess.run(['./build.sh'],cwd=P,env=env,check=True)
 sys.path.insert(0,str(P/'tools/pdf_runtime'));import pymupdf
 pdf=pymupdf.open(P/'main.pdf');text='\n'.join(p.get_text() for p in pdf)
 if '??' in text:raise RuntimeError('Paper has unresolved references')
 portrait=P/'acting_with_sampling_portrait.pdf'
 if portrait.exists():portrait.unlink()
 pdf.set_pagelayout('SinglePage');pdf.set_pagemode('UseNone');pdf.save(portrait,garbage=4,deflate=True)
 (P/'review/manuscript_text.txt').write_text(text);s=json.loads((P/'data/results_snapshot.json').read_text());v=json.loads((P/'review/verification.json').read_text());rows=[json.loads(l) for l in (P/'data/task_results.jsonl').open()]
 v.update(complete_cells=len(s['cells']),pending_cells=len(s['pending']),task_records=len(rows),pdf_pages=len(pdf),missing_as_failure_cells=sum(bool(c['missing_as_failure_n']) for c in s['cells'].values()),missing_as_failure_records=sum(bool(r.get('missing_as_failure')) for r in rows),refreshed_after_window501=True);(P/'review/verification.json').write_text(json.dumps(v,indent=2))
 with zipfile.ZipFile(P/'acting_with_sampling_source.zip','w',zipfile.ZIP_DEFLATED) as z:
  for pattern in ['main.tex','main.bbl','*.sty','references.bib','numbers.tex','build.sh','README.txt','review/verification.json']:
   for p in P.glob(pattern):z.write(p,p.relative_to(P))
  for folder in ['sections','tables','figures','data','scripts']:
   for p in (P/folder).rglob('*'):
    if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':z.write(p,p.relative_to(P))
 with zipfile.ZipFile(P/'acting_with_sampling_source.zip') as z:
  if z.testzip() is not None:raise RuntimeError('Source archive check failed')
 (D/'final_paper_verification.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
