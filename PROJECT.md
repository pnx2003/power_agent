# Power Agent Phase-1

This repository implements the `readme.md` specification for offline policy-only trajectory power reweighting on Terminal-Bench 2.1.

## Fixed experiment

- Dataset: `/cpfs01/pnx/terminal-bench-2-1/tasks` (89 tasks)
- Split: `artifacts/task_split.json`, ordered by `SHA256("power-agent-v1:" + task_name)`
- Pilot: all 20 dev tasks, 8 independent temperature-1 trajectories per task
- Model: `Qwen/Qwen3.6-35B-A3B`
- Agent: stock Terminus-2 control behavior plus strict telemetry recovery in `power_agent.telemetry_terminus:TelemetryTerminus`
- Raw trials: timestamped Harbor jobs under `/cpfs01/pnx/terminal-bench-2-1/jobs/`

## Commands

Run tests:

```bash
python -m pytest -q
```

Run the smoke gate:

```bash
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
python scripts/run_baseline.py --config configs/smoke.yaml
```

Run the fixed 20x8 pilot:

```bash
set -a
source /cpfs01/pnx/terminal-bench-2-1/pnx/.env
set +a
python scripts/run_baseline.py --config configs/baseline.yaml
```

Run actual low-temperature baselines (20 tasks x 3 attempts at each temperature):

```bash
python scripts/run_baseline.py --config configs/baseline.yaml --temperature 0.7 --attempts 3
python scripts/run_baseline.py --config configs/baseline.yaml --temperature 0.5 --attempts 3
python scripts/run_baseline.py --config configs/baseline.yaml --temperature 0.25 --attempts 3
```

Extract and analyze only after the fixed-count gate passes:

```bash
python scripts/extract_trajectories.py /absolute/path/to/harbor/job --output artifacts/trajectories.jsonl
python scripts/analyze_power.py artifacts/trajectories.jsonl \
  --temperature-data 0.7=artifacts/trajectories_t070.jsonl \
  --temperature-data 0.5=artifacts/trajectories_t050.jsonl \
  --temperature-data 0.25=artifacts/trajectories_t025.jsonl
```

The formal analyzer refuses fewer than 20 tasks or any task without exactly 8 valid temperature-1 trajectories. `--allow-incomplete` exists only for pipeline validation and must not be used for formal results.
