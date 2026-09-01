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

The 3-task x 2-attempt Harbor smoke is the final gate for multi-turn and AgentBay behavior before the fixed 20-task x 8-attempt run.
