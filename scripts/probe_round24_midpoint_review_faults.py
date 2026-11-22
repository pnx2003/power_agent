"""Independent fault-injection review of root source; stubs only, no VM/model."""
import asyncio,json,sys
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT));sys.path.insert(1,'/cpfs01/pnx/terminal-bench-2-1')
from scripts import probe_paired_midpoint_barrier_offline as p
from types import SimpleNamespace
OUT=ROOT/'artifacts/round24_midpoint_common_budget_review_20261012/actual_code_fault_review'
p.OUTPUT=OUT
class ResumeFailure(p.StubEnvironment):
 async def _unpause_branch_parent(self,container):
  if container=='stub-secondary':raise RuntimeError('synthetic_native_resume_failure')
  await super()._unpause_branch_parent(container)
class SlowResume(p.StubEnvironment):
 def __init__(self):super().__init__();self.release=asyncio.Event();self.entered=asyncio.Event()
 async def _unpause_branch_parent(self,container):
  if container=='stub-secondary':self.entered.set();await self.release.wait()
  await super()._unpause_branch_parent(container)
async def main():
 saved=json.loads((p.SOURCE/'collection.json').read_text())
 history=[p.turn(r) for r in json.loads((p.SOURCE/'secondary/public-history.json').read_text())]
 index=next(i for i in range(len(history)) if p.module.action_counts(history[:i])[0]==4)
 state=SimpleNamespace(turns=history[:index],partial=None);response=history[index].response;chat=SimpleNamespace(messages=[])
 actors,old,mid=await p.setup(saved,'resume_failure');env=ResumeFailure()
 for a in actors:a._environment=env;a.returned_budget.charge(100)
 results=await asyncio.gather(*(mid.arrive(i,state,chat,'public',response,False) for i in [0,1]),return_exceptions=True)
 failure=dict(midpoint_committed=mid.committed,error=mid.error,status=actors[0].collection.get('midpoint_status'),resume_error=actors[0].collection.get('midpoint_resume_error'),paused_containers=sorted(env.paused),results=[type(x).__name__ for x in results])
 assert failure['midpoint_committed'] and failure['error'] is None and failure['status']=='committed' and failure['paused_containers']==['stub-secondary']
 actors,old,mid=await p.setup(saved,'asymmetric_resume');env=SlowResume()
 for a in actors:a._environment=env;a.returned_budget.charge(100)
 tasks=[asyncio.create_task(mid.arrive(i,state,chat,'public',response,False)) for i in [0,1]]
 await env.entered.wait()
 await asyncio.sleep(0)
 asymmetric=dict(primary_arrive_returned=tasks[0].done(),secondary_arrive_returned=tasks[1].done(),paused_containers=sorted(env.paused),midpoint_status=actors[0].collection.get('midpoint_status'))
 assert asymmetric['primary_arrive_returned'] and not asymmetric['secondary_arrive_returned'] and asymmetric['paused_containers']==['stub-secondary']
 env.release.set();await asyncio.gather(*tasks)
 report=dict(stub_probe_completed=True,model_calls=0,actor_calls=0,VM_calls=0,root_files_modified=False,resume_failure=failure,asymmetric_resume=asymmetric,scope='Actual source behavior under synthetic fault injection. No native runtime/resource proof. Root requested required corrections; no collector code edited.')
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':asyncio.run(main())
