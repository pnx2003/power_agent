"""Bounded infrastructure-only resumes of already registered TB ablations."""
import json
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_main_ablation_round404 as driver
from scripts import run_terminal_research_round335 as native

original_run = native.run_job


def resume(folder, job, env, status):
    coverage = json.loads((ROOT / 'artifacts/tb_image_probe_round396.json').read_text())['coverage']['covered']
    job = dict(job, preloaded_image_tasks=sorted(coverage), cache_transport_round448=True)
    source = Path(job['source_snapshot'])
    for filename in ['tb21_cache_transport_round448.py', 'tb21_cached_image_round396.py']:
        shutil.copy2(ROOT / 'power_agent' / filename, source / 'power_agent' / filename)
    manifest = folder / 'terminal_manifest.json'
    if manifest.exists():
        rows = json.loads(manifest.read_text())['rows']
        scores = json.loads((folder / 'terminal_scores.json').read_text()).get('scores', {})
        job = dict(job, attempt_limit=2, unstarted_attempt_offsets={
            task: sum(r['task'] == task for r in rows)
            for task in job['tasks'] if task not in scores})
    return original_run(folder, job, env, status)


native.run_job = resume
if __name__ == '__main__':
    driver.runner.main()
