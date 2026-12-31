Acting with Sampling: Feedback-Conditioned Distribution Shaping for Language Agents

Contents
  main.pdf                 Full English manuscript in ACL review format.
  main.tex                 Main LaTeX file.
  sections/                Method, theory, experiments, and proof/configuration appendices.
  references.bib           References to primary papers and benchmark sources.
  tables/ and numbers.tex  Tables and prose values generated from one result snapshot.
  figures/                 Vector figures and preview images.
  data/results_snapshot.json  Complete-cell results and source provenance.
  data/complete_results.csv   Compact completed-result table.
  data/task_results.jsonl     Task/scenario outcomes used by the tables.
  data/runtime_diagnostics.json  Diagnostics from the selected 600-task main run.
  data/trace_costs.json       Complete runtime token and request accounting.
  data/baseline_trace_costs.json  Base/Sentry/GWA selected-trajectory physical costs.
  data/paired_uncertainty.json  Paired task and scenario bootstrap intervals.
  data/success_case_studies.json  Public tool traces, controller states and verifier records for two successful cases.
  figures/motivation.pdf     Binary examples of sharpening and broadening.
  figures/fcd_overview.pdf   FCD overview and recorded ClawArena-Team recovery window.
  figures/ablation_heatmap.pdf  Scores and changes from tables/ablations.tex.
  figures/expense_case.pdf   Main-text expense reclassification example.
  figures/additional_cases.pdf  Appendix product launch and credit review examples.
  The overview and case studies include editable SVG files.
  data/credit_review_case.json  Fixed-seed credit-review traces, controller states, checks and source paths.
  review/story_evidence_audit.txt  Chinese assessment of which narrative claims the experiments support.
  The earlier case illustrations remain available separately from the manuscript figures.
  scripts/                 Result collection and figure/table rendering.
  build.sh                 Compile the document.

Editorial scope
  One fixed main method per benchmark/backbone and its designated controls.
  Base, matched static where reported, and FCD share reference parameters within each comparison.
  Component ablations and author baselines are reported as separate methods.
  Formal groups missing at most five tasks/scenarios score the missing units as failures; larger incomplete groups remain blank.
  Raw logs are unchanged; missing assignments are identified in task_results.jsonl and results_snapshot.json.
  AutomationBench Base/main and Qwen3.5 formal controls score unfinished tasks as failures on the 600-task roster.
  Cells under implementation review remain blank; raw outcomes and reasons are retained in data/results_under_review.json.
  For main seeds see data/three_seed_results.csv. The ClawArena-Team main,
  confirmation and single-run ablation results use different evaluation sets.
  The manuscript tables and data/three_seed_results.csv report the current summaries.
  The original JSON snapshots retain their recorded provenance. The rendering scripts apply the manuscript corrections.
  The evaluation populations for the other backbones, comparisons, and diagnostic studies are described in the manuscript.
  Development candidates and duplicate runs are not additional manuscript rows.
  The analytical objective is the local KL-regularized surrogate defined in the paper.
  The narrative studies sampling as a channel for within-task adaptation in a frozen agent.

Build
  ./build.sh
  A standard latexmk installation is used if present; otherwise system Tectonic or
  tools/tectonic is used. The source archive does not bundle compiler binaries.
  Overleaf: upload the source archive and select main.tex. Use pdfLaTeX or XeLaTeX.

Refresh numerical assets in the original research workspace
  python scripts/collect_results.py
  python scripts/collect_runtime.py
  python scripts/collect_trace_costs.py
  python scripts/collect_baseline_trace_costs.py
  python scripts/collect_uncertainty.py
  python scripts/render_assets.py
  python scripts/render_three_seed.py
  python scripts/render_ablation_heatmap.py  # requires reportlab
  python scripts/render_success_cases.py
  python scripts/render_credit_review_case.py
  ./build.sh
  Refreshing reads experiment records and does not launch or modify any experiment.

Original experiment records: /cpfs01/pnx/paper_results
