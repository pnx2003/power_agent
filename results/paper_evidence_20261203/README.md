# Manuscript result and execution-log backup

This directory supplements the [current manuscript and numerical assets](../../paper/feedback_conditioned_sampling/) and the [fixed-seed confirmation records](../confirmation_20261121/).

- `sources/`: original experiment execution logs, scorer outputs, task manifests, protocols, and archive metadata. Source-relative paths are retained.
- `reported_outcomes/`: all 14,450 task/scenario records used by the versioned result snapshot, grouped into 170 original-source groups. These files are projections of the existing manuscript `task_results.jsonl`; they are not fresh evaluations or independent raw logs.
- `MANIFEST.json`: source-to-backup mapping, file roles and byte sizes, redaction counts, and the outcome-group index.

The original manuscript data includes the 102-cell snapshot, task-level outcomes, runtime and token costs, paired uncertainty, success cases, and three-seed records. Use the current `three_seed_results.csv`, table files, and rendering scripts together: the manuscript's README documents corrections applied to the historical JSON snapshots. The existing confirmation package preserves registered seeds, zero-filled readouts, and dependency-repair results.

Full interaction trajectories, model-serving/gateway request logs, model weights, and installed environments are omitted. Available execution logs are retained, including failures and continuation attempts, so their presence does not imply every source run completed. Authentication literals, if found, are replaced in publication copies; original local files are unchanged. This package preserves evidence and does not claim a standalone rerun without the benchmark environments and external data.
