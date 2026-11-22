"""Exercise actual new driver prepare-only for all14; no Trial/model/VM creation."""
import asyncio,contextlib,io,json
from pathlib import Path
from types import SimpleNamespace
from scripts import run_paired_midpoint_guide_collection as driver
from scripts.paired_midpoint_collection_support import ROOT,protocol_record
REPORT=ROOT/'artifacts/paired_midpoint_fixed8_continuation_prelaunch_round26_20261012.json'
OUTPUT=ROOT/'artifacts/paired_midpoint_fixed8_continuation_driver_prepare_round26_20261012.json'
def namespace(argv):
    fields={};words=argv[3:];i=0
    while i<len(words):
        flag=words[i][2:].replace('-','_')
        if flag in ('fit_allowed','head_barrier'):fields[flag]=True;i+=1
        else:fields[flag]=words[i+1];i+=2
    fields['capture_batches']=int(fields['capture_batches']);fields['seed']=int(fields['seed']);fields['prepare_only']=True
    return SimpleNamespace(**fields)
async def main():
    report=json.loads(REPORT.read_text());rows=[]
    for r in report['remaining_configurations']:
        args=namespace(r['argv_after_root_review']);stream=io.StringIO()
        with contextlib.redirect_stdout(stream):await driver.main(args)
        actual=json.loads(stream.getvalue());expected=json.loads(Path(r['configuration']).read_text())
        assert actual['configuration']==expected and actual['actor_calls']==0
        args.prepare_only=False
        try:protocol_record(args)
        except ValueError as error:blocked='config-review only' in str(error)
        else:blocked=False
        assert blocked
        rows.append(dict(role=r['role'],task=r['task'],actual_driver_prepare_passed=True,configuration_exactly_equal=True,unapproved_launch_blocked=True,own_native_fork_canary=r['own_initial_fork_canary']))
    out=dict(passed=len(rows)==14,actor_calls=0,model_calls=0,VM_calls=0,heldout_read=False,rows=rows,scope='Actual14 driver main prepare-only path, not14 native actor runs or permissions')
    OUTPUT.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=out['passed'],output=str(OUTPUT),actual_driver_prepares=len(rows))))
if __name__=='__main__':asyncio.run(main())
