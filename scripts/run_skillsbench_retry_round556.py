"""Share worker capacity with existing cohorts, using the recovering worker loop."""
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
source=(R/'scripts/run_skillsbench_retry_round315.py').read_text()
capacity="    def capacity():\n        spec=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text())\n        active=0\n        for path in spec.get('parallel_active_manifests556',[]):\n            p=Path(path)\n            if p.exists():active+=sum(r.get('phase')=='running' for r in json.loads(p.read_text())['rows'])\n        for path in spec.get('parallel_reserved_manifests556',[]):\n            p=Path(path)\n            if p.exists():active+=int(any(not r.get('valid') for r in json.loads(p.read_text())['rows']))\n        return max(0,MAX_WORKERS_PER_ARM-active)\n"
needle='    # A worker that temporarily sees an empty queue'
assert source.count(needle)==1
source=source.replace(needle,capacity+needle)
needle="                if name in busy or time.monotonic()-last_start.get(name,0)<10:continue"
assert source.count(needle)==1
source=source.replace(needle,needle+"\n                if name not in active and len(futures)>=capacity():continue")
exec(compile(source,str(R/'scripts/run_skillsbench_retry_round315.py'),'exec'),globals())
