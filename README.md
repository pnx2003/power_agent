# Power Agent / Feedback-Conditioned Decoding

Research code and manuscript for **Acting with Sampling: Feedback-Conditioned Distribution Shaping for Language Agents**. The current work studies feedback-conditioned decoding (FCD) on Terminal-Bench 2.1, ClawArena-Team, SkillsBench, and AutomationBench. Earlier policy-only trajectory power experiments remain in the source tree as research history.

## Contents

- `power_agent/`: sampling controllers, benchmark adapters, and analysis modules.
- `scripts/`: experiment launchers, recovery tools, and analysis scripts, including historical research variants.
- `tests/`, `configs/`: source tests and experiment configurations.
- [`paper/feedback_conditioned_sampling/main.pdf`](paper/feedback_conditioned_sampling/main.pdf): current manuscript, with LaTeX sources, editable figures, rendering scripts, and compact result data alongside it.
- [`results/confirmation_20261121/`](results/confirmation_20261121/): fixed-seed confirmation protocol, zero-filled readout, Claw dependency-repair results, and trajectory evidence.

- [`results/paper_evidence_20261203/`](results/paper_evidence_20261203/): execution logs, compact scorer outputs and manifests, and source-indexed manuscript outcomes.

## Local setup

Use Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

The package dependencies cover the offline analysis utilities. Live benchmark experiments additionally require the corresponding benchmark checkouts, model-serving stack, and runtime integrations. Historical launchers contain paths from the original research cluster; they require adaptation before use on another machine. Model weights, benchmark datasets, external repositories, credentials, containers, and raw run directories are not included.

## Current experiment entry points

- `scripts/run_paper_confirmation_round628.py`: original fixed-seed campaign (3101, 3102, 3103).
- `scripts/independent_resume_round629.py`: independent per-machine continuation queues.
- `scripts/launch_independent_node_round629.py`: detached queue launcher.
- `scripts/repair_claw_dependencies_round630.py`: reruns for recorded missing-ripgrep failures.
- `scripts/analyze_zero_fill_round631.py`: full-roster readout with unfinished tasks scored as zero.
- `power_agent/claw_precision_round630.py`: experimental error adapter; it was not used in the reported dependency-repair runs.

The experiment scripts read the original `artifacts/` layout, which is intentionally not uploaded. Published result snapshots, selected execution logs, and compact score/manifests are copied under `results/`; full interaction trajectories remain outside this repository. These records do not replace all raw inputs needed to rerun an analysis or experiment.

## Manuscript

```bash
cd paper/feedback_conditioned_sampling
./build.sh
```

Install `latexmk` with a suitable TeX distribution, or Tectonic. The compiler binary and its cache are excluded. Existing figure assets are included. Regenerating evidence-based figures or refreshing result tables requires access to their original experiment records.

## Interpreting the results

Standard Base and matched-static controls are different comparisons. Matched static keeps FCD's normal decoding parameters while disabling recovery. Historical Base comparisons use different seeds and are descriptive. The fixed-seed confirmation supports an AutomationBench gain over matched static; the Claw timing control does not establish an advantage over randomized intervention. Zero-filled results retain all registered tasks, and their JSON records identify missing outcomes. The manuscript distinguishes its original selected-seed results from independent confirmation runs.

`PROJECT.md` and `readme.md` describe the earlier trajectory-power study rather than the current FCD manuscript.
