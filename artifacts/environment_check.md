# Environment check

- Checked at: 2026-09-01 UTC
- Benchmark root: `/cpfs01/pnx/terminal-bench-2-1`
- Benchmark Git commit: `36d417f56c293b8271b306a0e4c566f58e98c153`
- Harbor: `0.18.0` from `/cpfs01/pnx/miniconda3/envs/tb2.1/bin/harbor`
- Environment backend: `pnx.agentbay_env:AgentBayEnvironment`
- Model endpoint configured for AgentBay: `http://109.22.115.83:8000/v1`
- Local endpoint check: `http://127.0.0.1:8000/v1`
- Served model: `Qwen/Qwen3.6-35B-A3B`
- Server process: SGLang, tensor parallel size 4, deterministic inference enabled
- Server concurrency: `max_running_requests=8` (restarted from 1 after excluded
  pilot runs showed single-request queuing could exceed the trajectory timeout)
- Model context length reported by `/v1/models`: 262144
- Secrets: `pnx/.env` exists; secret values are not copied into this repository or run metadata

## Rollout telemetry checks

Direct OpenAI-compatible chat returned one logprob for every completion token string. The SGLang-native `/generate` endpoint returned exact `output_ids` and one logprob per ID. The stock OpenAI adapter did not include numeric token IDs even with `return_token_ids=true`, so `power_agent.telemetry_terminus:TelemetryTerminus` supplies strict local-tokenizer recovery and rejects ambiguous mappings.

An isolated telemetry request through the Harbor `LiteLLM` path returned:

- prompt usage: 15 tokens
- reconstructed prompt IDs: 15
- completion IDs: 148
- completion logprobs: 148
- completion ID/logprob alignment: yes

After increasing server concurrency, the same isolated path was rechecked before
the formal run: prompt usage/IDs were 15/15 and completion IDs/logprobs were
404/404. The model, tokenizer, tensor parallelism, deterministic sampling, and
exact-logprob server patch were unchanged.

The 3-task x 2-attempt Harbor smoke completed in 19m 18s with 6/6 trials and no
Harbor exceptions. All six extracted trajectories contained prompt token IDs for
every turn, and every completion token ID sequence was exactly aligned with its
logprob sequence. Rewards were 2 passes and 4 failures; reward balance is not a
telemetry acceptance criterion. See `artifacts/smoke_report.md` for the per-trial
audit and schema example. This passes the final gate for the fixed 20-task x
8-attempt run.
