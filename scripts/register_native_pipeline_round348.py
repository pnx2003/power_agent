"""Infrastructure-only snapshot: move the eight-slot limit to native HTTP calls."""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import run_research_supplement_round326 as campaign

SOURCE=campaign.D/'terminal_source_round348'


def patch_driver(code):
    old="    claim = None\n    while claim is None:\n"
    assert code.count(old)==1
    code=code.replace(old,"    native_slots=bool(row.get('native_request_slot_admission'))\n    claim = None\n    while claim is None and not native_slots:\n")
    old='    class BilledLLM(TB21LocalSamplingAgent.LLM_CLASS):\n'
    assert code.count(old)==1
    code=code.replace(old,old+'''        async def _post_generate(self,payload):
            if not native_slots:
                return await super()._post_generate(payload)
            from power_agent.native_request_slots_round348 import native_request_slot
            self._native_slot_serial=getattr(self,'_native_slot_serial',0)+1
            async with native_request_slot(row['endpoint'],name,self._native_slot_serial):
                return await super()._post_generate(payload)
''')
    code=code.replace('            if cleaned:\n                release(',
                      '            if cleaned and claim is not None:\n                release(')
    code=code.replace("            release(claim['token'], 'trial_creation_failed_before_actor')",
                      "            if claim is not None:release(claim['token'], 'trial_creation_failed_before_actor')")
    code=code.replace("                   phase='admitted', started_at=stamp(), source=str(SOURCE))",
                      "                   phase='admitted', started_at=stamp(), source=str(SOURCE), native_request_slot_admission=native_slots)")
    compile(code,'native-slot-driver348','exec')
    return code


def main():
    r=campaign.D;path=r/'plan.json';plan=json.loads(path.read_text())
    if 'native_pipeline_round348' in plan:print('Already registered');return
    priority=set(plan['terminal_priority_round345']['priority']);updated=[]
    if not SOURCE.exists():shutil.copytree(r/'terminal_source_round342',SOURCE,
        ignore=shutil.ignore_patterns('__pycache__','*validation*.json','*inputs.json'))
    shutil.copyfile(ROOT/'power_agent/native_request_slots_round348.py',SOURCE/'power_agent/native_request_slots_round348.py')
    driver=SOURCE/'scripts/tb21_two_machine_round68.py';driver.write_text(patch_driver(driver.read_text()))
    for job in plan['jobs']:
        if job['id'] not in priority:continue
        folder=r/'jobs'/job['id']
        if (folder/'terminal_manifest.json').exists():continue
        job.update(source_snapshot=str(SOURCE),live_trial_limit=16,native_request_slot_admission=True)
        updated.append(job['id'])
    plan['native_pipeline_round348']=dict(at=campaign.now(),parallel_batches=3,live_trials_per_new_batch=16,
        physical_requests_per_endpoint=8,updated_unstarted_jobs=updated,
        method_unchanged=True,prompts_verifiers_resources_timeouts_unchanged=True,
        reason='Preparation, tool waits and verification must not hold physical model request slots.',
        accounting='Legacy running actors still occupy one conservative slot; new actors acquire/release around every native generation, including transport failures. All physical usage remains logged.',
        preparation_note='Up to three tuning batches overlap; new batches have16 live trial processes each. Extra preparatory VMs are not counted as simultaneous model generations.')
    shutil.copyfile(path,r/'plan_before_round348.json');campaign.write(path,plan)
    print(json.dumps(plan['native_pipeline_round348'],indent=2))


if __name__=='__main__':main()
