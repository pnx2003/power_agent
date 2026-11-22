"""Repair transitive marker closure while freezing the original 23 wheel versions."""
from datetime import datetime, timezone
from email.parser import BytesParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from zipfile import ZipFile
from packaging.markers import Variable
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/tmax_public_setup_wheel_cache_20261011/task_000001_1a03ebc5_local_proxy_fallback/manifest.json'
OUTPUT=ROOT/'artifacts/tmax_public_setup_wheel_cache_20261011/task_000001_1a03ebc5_native_marker_closure'
PROXIES=('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY')
PIP_PATH='/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages'

def utc(): return datetime.now(timezone.utc).isoformat()

def variables(nodes):
 result=set()
 for node in nodes:
  if isinstance(node,list):result.update(variables(node))
  elif isinstance(node,tuple):
   result.update(part.value for part in node if isinstance(part,Variable))
 return result

def audit(directory,source,native_debug_path=None):
 native=source['native_python'];version='.'.join(map(str,native['python_version']))
 environment=dict(python_version='.'.join(map(str,native['python_version'][:2])),python_full_version=version,
  implementation_version=version,implementation_name=native['implementation'],platform_python_implementation='CPython',
  platform_machine=native['machine'],platform_system='Linux',sys_platform='linux',os_name='posix',extra='')
 supported=set((native_debug_path or SOURCE.parent/'native_pip_debug.txt').read_text().splitlines())
 supported={s.strip() for s in supported}
 metadata={};rows=[];errors=[]
 for path in sorted(directory.glob('*.whl')):
  name,wheel_version,_,tags=parse_wheel_filename(path.name)
  matching=sorted(str(t) for t in tags if str(t) in supported)
  with ZipFile(path) as z:
   meta=BytesParser().parsebytes(z.read(next(p for p in z.namelist() if p.endswith('.dist-info/METADATA'))))
  key=canonicalize_name(meta['Name']);metadata[key]=meta
  requires_python=meta.get('Requires-Python','')
  python_ok=not requires_python or SpecifierSet(requires_python).contains(version,prereleases=True)
  if not python_ok:errors.append(dict(package=key,error='Requires-Python mismatch',requires_python=requires_python))
  if not matching:errors.append(dict(package=key,error='Native wheel tag mismatch'))
  rows.append(dict(file=str(path),bytes=path.stat().st_size,package=key,version=str(wheel_version),native_compatible_tags=matching,
   requires_python=requires_python,requires_python_allows_native=python_ok))
 installed={r['package']:r['version'] for r in rows}
 edges=[];missing=[]
 for name,meta in metadata.items():
  for raw in meta.get_all('Requires-Dist',[]):
   requirement=Requirement(raw)
   used=variables(requirement.marker._markers) if requirement.marker else set()
   unknown=used-set(environment)
   if unknown:errors.append(dict(package=name,error='Unobserved native marker variables',variables=sorted(unknown)));continue
   active=not requirement.marker or requirement.marker.evaluate(environment)
   edge=dict(parent=name,requires_dist=raw,marker_variables=sorted(used),active_for_native=active)
   if active:
    key=canonicalize_name(requirement.name);actual=installed.get(key)
    edge.update(dependency=key,actual_wheel_version=actual,constraint_satisfied=bool(actual and requirement.specifier.contains(actual,prereleases=True)))
    if not edge['constraint_satisfied']:
     if actual:errors.append(dict(package=name,error='Existing pinned version violates dependency constraint',requires_dist=raw,version=actual))
     else:
      # Root public specs have no extras and none of these active dependencies requests extras.
      if requirement.extras:errors.append(dict(package=name,error='Active dependency requests extra evaluation',requires_dist=raw))
      missing.append(requirement.name+str(requirement.specifier))
   edges.append(edge)
 return dict(native_marker_environment=environment,wheels=rows,total_bytes=sum(r['bytes'] for r in rows),
  all_wheels_native_tag_compatible=all(r['native_compatible_tags'] for r in rows),requires_python_allows_native=all(r['requires_python_allows_native'] for r in rows),
  evaluated_requires_dist_edges=edges,missing_native_dependencies=sorted(set(missing)),constraint_errors=errors,
  full_native_dependency_closure_passed=not missing and not errors)

def main():
 for key in PROXIES:os.environ.pop(key,None)
 source=json.loads(SOURCE.read_text());OUTPUT.mkdir(parents=True,exist_ok=True)
 for row in source['wheels']:
  old=Path(row['file']);new=OUTPUT/old.name
  shutil.copyfile(old,new)
 report={k:source[k] for k in ['native_python','native_compatible_tag_count','target_platforms','target_abis','requirements','original_public_script']}
 report.update(phase='native_marker_closure_repair',started_at=utc(),pid=os.getpid(),source_manifest=str(SOURCE),model_calls=0,
  original_23_versions_fixed=True,transport_attempts=[],native_install_not_yet_validated=True,
  marker_evaluation='Every Requires-Dist evaluated against observed native 3.10.12 fields; irrelevant host kernel fields never used',
  local_resolver_interpreter=subprocess.check_output(['/usr/bin/python3.10','--version'],text=True).strip())
 def save(): (OUTPUT/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
 constraints=OUTPUT/'original_resolved_versions.constraints.txt'
 constraints.write_text(''.join(row['package']+'=='+row['version']+'\n' for row in source['wheels']))
 initial=audit(OUTPUT,source);report['initial_native_marker_audit']=initial;save()
 base=['/usr/bin/python3.10','-m','pip','download','--dest',str(OUTPUT),'--find-links',str(OUTPUT),'--constraint',str(constraints),
  '--index-url','https://pypi.org/simple','--only-binary=:all:','--python-version','3.10.12','--implementation','cp','--timeout','60','--retries','1']
 for abi in report['target_abis']:base+=['--abi',abi]
 for platform in report['target_platforms']:base+=['--platform',platform]
 environment=os.environ.copy();environment['PYTHONPATH']=PIP_PATH
 # A native-version interpreter resolves the missing transitive dependencies; audit then checks exact 3.10.12.
 current=initial
 for round_id in range(3):
  if not current['missing_native_dependencies'] or current['constraint_errors']:break
  command=base+current['missing_native_dependencies']
  for proxy in (False,True):
   transport='direct_all_six_proxy_env_unset' if not proxy else 'bounded_localhost_proxy_after_this_direct_attempt_failed'
   child=environment.copy()
   if proxy:child.update(http_proxy='http://127.0.0.1:7897',https_proxy='http://127.0.0.1:7897')
   attempt=dict(round=round_id,transport=transport,command=command,started_at=utc())
   stem=f'dependency_download_round{round_id}_'+('fallback' if proxy else 'direct')
   with (OUTPUT/(stem+'.stdout')).open('w') as out,(OUTPUT/(stem+'.stderr')).open('w') as err:
    try:return_code=subprocess.run(command,env=child,stdout=out,stderr=err,timeout=180 if not proxy else 900).returncode
    except subprocess.TimeoutExpired:return_code=124
   attempt.update(ended_at=utc(),return_code=return_code);report['transport_attempts'].append(attempt);save()
   if not return_code:break
  if return_code:break
  current=audit(OUTPUT,source)
 fixed=[]
 for row in source['wheels']:
  old=Path(row['file']);new=OUTPUT/old.name
  fixed.append(dict(file=new.name,version=row['version'],bytes_unchanged=old.read_bytes()==new.read_bytes()))
 report.update(current,original_23_byte_equal_copies=fixed,ended_at=utc())
 report['phase']='ready_for_native_install' if current['full_native_dependency_closure_passed'] and all(r['bytes_unchanged'] for r in fixed) else 'native_dependency_closure_failed'
 (OUTPUT/'native_pip_debug.txt').write_text((SOURCE.parent/'native_pip_debug.txt').read_text())
 save();print(json.dumps(dict(phase=report['phase'],manifest=str(OUTPUT/'manifest.json'),wheel_count=len(report['wheels']),full_native_dependency_closure_passed=report['full_native_dependency_closure_passed'])),flush=True)

if __name__=='__main__':main()
