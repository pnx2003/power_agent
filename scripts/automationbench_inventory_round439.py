"""Export the installed public task inventory using its native Python runtime."""
import json
import sys
from pathlib import Path

BENCH = Path('/cpfs01/pnx/co-harness/HarnessForge/external/automationbench-v1.0.6')
sys.path.insert(0, str(BENCH))
from automationbench.domains import PUBLIC_DOMAINS, get_combined_dataset

dataset = get_combined_dataset(list(PUBLIC_DOMAINS))
tasks = []
for row in dataset:
    info = json.loads(row['info']) if isinstance(row['info'], str) else row['info']
    user = next(m['content'] for m in row['prompt'] if m['role'] == 'user')
    tasks.append(dict(name=info['task_name'], user=user))
output = Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(dict(domains=PUBLIC_DOMAINS, tasks=tasks), ensure_ascii=False))
print(json.dumps(dict(tasks=len(tasks), domains=PUBLIC_DOMAINS)))
