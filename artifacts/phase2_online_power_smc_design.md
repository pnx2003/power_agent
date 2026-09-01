# Receding-Horizon Policy-Only Power-SMC for Terminal Agents

## Status and entry gate

This is a design document only. Implementation starts only if Phase 1 concludes GO: self-likelihood must rank success above failure, strict or clearly declared heuristic power must improve expected reward beyond length bias, and usable alpha values must retain adequate ESS.

## Target and proposal

At committed history `h_t`, maintain `N=8` isolated particle environments and roll each particle for `H=2` or `H=4` agent turns. The first implementation uses the base policy at temperature 1 as proposal `q=pi`. Environment transitions are executed, never scored. The incremental policy-only log weight is:

```text
delta log w_t = (alpha - 1) log pi(a_t | h_t)
```

Thus no environment transition probability and no second teacher-forced model scoring call is required. All action token logprobs must come from the behavior policy at generation time. Reward, verifier output, benchmark tests, and oracle solutions are unavailable to propagation, weighting, resampling, and action commitment.

## Control loop

1. Start from the current committed real terminal state and its complete agent history.
2. Create `N` particle states using a verified clone/snapshot mechanism, or create clean environments and replay the exact committed prefix.
3. For each particle, sample one complete agent turn from the temperature-1 base policy.
4. Execute the parsed commands in that particle only and record the actual terminal observation.
5. Add `(alpha-1) * sum_token log pi(token | prefix)` to the particle log weight.
6. Continue steps 3-5 until horizon `H`, terminal state, or failure.
7. Normalize in log space. Record ESS, maximum weight, and unique ancestors. Resample only if the declared threshold is crossed, initially `ESS/N < 0.5`.
8. Sample one particle using policy-only normalized weights. Commit only its first agent action to the main environment.
9. Discard speculative states and repeat from the new committed state.

Selecting an argmax particle is a different decision rule and must be a named ablation, not silently substituted for sampling.

## Environment-state capability audit

Harbor 0.18.0 and the local AgentBay backend must be tested for explicit clone, snapshot, checkpoint, or fork APIs before choosing a backend. An API name alone is insufficient: restoration must be validated by state hashes and behavior tests.

The audit matrix is:

| State dimension | Required check |
|---|---|
| Filesystem | file content, metadata, working directory, open/deleted files |
| Processes | running processes, process groups, background jobs, signals |
| tmux | pane content, shell state, foreground command, terminal dimensions |
| Environment | exported variables, shell options, aliases, current directory |
| Randomness | task RNG, process RNG, time-dependent sources |
| Network | sockets, remote writes, downloads, irreversible external effects |

No particle method may claim exact branching unless every task-relevant dimension is restored. Sibling particles must not share writable state.

## Backend options

### A. Replay-based particles

Start a clean task environment and replay every committed command batch and required wait event. After replay, assert filesystem manifests and terminal observation hashes where deterministic. This is the default fallback if no reliable snapshot API exists.

Limitations: replay can diverge for stochastic commands, clocks, network access, background processes, interactive programs, and nondeterministic package resolution. The transcript is not a complete environment state.

### B. Docker snapshot/commit

Use only if an isolated container backend is available and tests show sufficient semantics. A filesystem commit generally does not preserve running processes, tmux state, kernel state, sockets, random state, or external side effects. Those losses must be explicit and may make this option invalid for a task.

### C. Custom forkable backend

Implement only if A and B fail and Phase 1 is GO. The interface should expose `snapshot() -> StateID`, `clone(StateID) -> Environment`, `restore(StateID)`, and `state_fingerprint()`. Every clone operation must be isolated, bounded, and cleaned up after the receding-horizon decision.

## ESS-calibrated alpha

Start with the Phase-1 alpha grid, not reasoning-task defaults. Long horizons add log likelihood over many tokens, so a small `alpha-1` can produce large log-weight spread. If Phase 1 finds alpha around 1.02-1.1 useful while alpha 4 collapses, adapt alpha at each decision to a target ESS ratio, initially 0.5-0.8. Solve for alpha by monotonic bisection on the observed particle scores, cap it to the predeclared dev range, and log both the unconstrained and capped value.

Adaptive alpha remains reward-blind. Its target is weight health, not verifier success.

## Required telemetry

For every particle and turn store parent ID, ancestor ID, environment state ID, prompt and completion token IDs, completion logprobs, parsed action, command batch, observation hash, terminal/error status, model ID/version, sampler configuration, wall time, model calls, environment calls, cumulative log weight, normalized weight, ESS before/after resampling, and resampling seed. Never store API secrets.

## Evaluation

Compare at matched model tokens, environment calls, and wall time:

- one ordinary temperature-1 trajectory;
- IID whole-trajectory sampling with the same environment-call budget;
- fixed-alpha Power-SMC for Phase-1-supported alpha values;
- ESS-calibrated Power-SMC;
- `H=2` versus `H=4`;
- no-resampling versus ESS-triggered resampling;
- sampled commitment versus max-weight commitment.

Report task-level bootstrap confidence intervals, pass@1, environment/tool cost, latency, failure rate, particle ESS, maximum weight, unique ancestors, replay/snapshot fidelity failures, and oracle coverage only as an upper bound. Resampled particles and shared-prefix siblings are correlated and must not be treated as IID trajectories.

## Stop conditions

Do not proceed if Phase 1 is NO-GO, completion behavior logprobs are missing, particle state restoration fails, speculative actions have irreversible external effects, ESS collapses at every useful alpha, or gains disappear under matched-budget IID and actual low-temperature baselines.

