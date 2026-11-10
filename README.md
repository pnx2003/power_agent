# Acting with Sampling

Research code for **Feedback-Conditioned Distribution Shaping (FCD)** for language agents.

[Read the paper](paper/feedback_conditioned_sampling/acting_with_sampling_portrait.pdf) · [LaTeX source](paper/feedback_conditioned_sampling/main.tex)

FCD uses public tool feedback and repeated action–observation patterns to adjust the next thought and action sampling distributions. The controller exposes separate temperature and presence-penalty parameters for each phase. It does not consume final task-verifier rewards when choosing these parameters.

## Install and inspect a sampling plan

```bash
python -m pip install -e '.[dev]'
python scripts/fcd_plan.py --benchmark automationbench --messages examples/messages.json
python scripts/fcd_plan.py --benchmark automationbench --messages examples/messages.json \
  --config configs/automation_qwen36_candidates.json --candidate precision_mild
python -m pytest
```

The plan command runs the production feedback controller on conversation history. It prints sampling parameters; it does not run a benchmark or call a model. Integrate `thought_parameters` and `action_parameters` with a serving engine that supports the reasoning/action boundary, temperature, top-p, top-k and presence penalty. The phase continuation shares the response token budget and preserves the generated token prefix.

## Code map

| Component | Implementation |
|---|---|
| Feedback state, typed errors and recurrence | `power_agent/progress_sampling_round355.py` |
| Five component ablations | `power_agent/main_experiment_components_round404.py` |
| ClawArena conversation adapter | `power_agent/clawarena_progress_round371.py` |
| SkillsBench phase parameters | `power_agent/skills_params_round509.py` |
| AutomationBench API feedback | `power_agent/automationbench_feedback_round468.py` |
| AutomationBench calibrated parameters | `power_agent/automation_qwen_params_round506.py` |
| Terminal-Bench agent integration | `power_agent/tb21_progress_sampling_round355.py` |
| Sentry, Sentinel and GWA integrations | `power_agent/*_paper_round400.py`, `power_agent/*_author_round401.py`, `power_agent/tb21_*round40*.py` |
| Live reasoning and streaming cancellation | `power_agent/live_responses_round554.py`, `power_agent/skillsbench_stream_relay_round556.py` |

The numbered modules retain their names so the manuscript configurations and existing integrations remain traceable. Additional modules in the package are dependencies of these implementations.

## Experiments and external dependencies

The paper evaluates Terminal-Bench 2.1, SkillsBench, ClawArena-Team (including audio), and AutomationBench. `configs/paper_method_configs.json` contains available paper-selected sampling configurations. `configs/automation_qwen36_candidates.json` records four ongoing full-roster candidates separately from the paper selection.

The original benchmark gateway integrations are included under `scripts/`. Full evaluations additionally require the relevant benchmark checkout, its task environments and evaluator, a model endpoint, and deployment configuration. The research gateways retain workspace-specific artifact/model paths; adapt these to your deployment before running them. They are not the installation entry point above.

Author baseline code is downloaded separately:

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
python scripts/fetch_baselines.py
```

Install each author's dependencies following its own documentation. Terminal adapters require Harbor; native serving integrations require SGLang and a compatible model tokenizer. Baseline monitors, embedding models and audio model weights are external assets. See [third_party/README.md](third_party/README.md).

## Paper

The manuscript PDF, LaTeX sections, bibliography, style file, figures and generated tables are included. Build with a standard LaTeX installation:

```bash
cd paper/feedback_conditioned_sampling
bash build.sh
```

The PDF contains the currently reported tables. Raw run records, task-level results, model weights, checkpoints, environments, logs and cloud credentials are excluded from this source release. The ongoing four-configuration AutomationBench campaign is not substituted into the manuscript tables.

## Validation

The source release passes 60 unit tests covering feedback state, phase parameters, ablations and streaming behavior. The included LaTeX source builds without the original experiment records. Workspace-specific cloud scheduler and live-model integration tests are outside this lightweight release.
