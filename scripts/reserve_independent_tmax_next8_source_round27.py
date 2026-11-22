"""Reserve the next eight public tasks before weak-critic fitting or rewards."""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from harbor.registry.client.package import PackageDatasetClient
from harbor.tasks.client import TaskClient


async def main():
    output = ROOT/'artifacts/tmax_independent_next8_source_round27_20261012.json'
    task_root = ROOT/'data/tmax_independent_next8_tasks_round27_20261012'
    if output.exists():
        raise RuntimeError('Reservation history exists; inspect it instead of replaying')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    metadata = await PackageDatasetClient().get_dataset_metadata('tmax/TMax-15K-Harbor@latest')
    ordered = sorted(metadata.task_ids, key=lambda item: item.name)
    prior = json.loads((ROOT/'artifacts/tmax_executable_cohort16_source_20261011.json').read_text())
    if [item.name for item in ordered[:16]] != prior['candidate_names']:
        raise RuntimeError('Public source order changed; no automatic cohort substitution')
    selected = ordered[16:24]
    record = dict(at=datetime.now(timezone.utc).isoformat(),
                  source='https://hub.harborframework.com/datasets/tmax/TMax-15K-Harbor/latest',
                  resolved_public_task_count=len(ordered),
                  selection='Sorted public source indexes16..23, fixed before instruction, verifier or reward review',
                  names=[item.name for item in selected], original_first16_names_unchanged=True,
                  task_root=str(task_root), six_proxy_variables_unset=True,
                  model_calls=0, VM_calls=0, task_rewards_read=False,
                  purpose='Independent future validation cohort excluded before public density-ratio fitting',
                  download_completed=False)
    output.write_text(json.dumps(record, indent=2)+'\n')
    result = await TaskClient().download_tasks(selected, output_dir=task_root, export=True)
    record.update(download_completed=True, paths=[str(p) for p in result.paths],
                  download_seconds=result.total_time_sec,
                  public_instruction_paths=[str(p/'instruction.md') for p in result.paths])
    output.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
