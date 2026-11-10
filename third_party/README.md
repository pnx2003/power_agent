# External author implementations

The repository includes our adapters. Fetch the authors' code with `python scripts/fetch_baselines.py`:

| Adapter | Upstream | Expected local directory |
|---|---|---|
| Sentry | https://github.com/nuglifeleoji/Sentry | `paper_baselines_round400/Sentry` |
| GWA | https://github.com/giansha/Global-Workspace-Agents | `paper_baselines_round400/GWA` |
| Sentinel | https://github.com/sunnydubey1111/agent-trajectory-sentinel | `paper_baselines_round400/sentinel` |

Upstream implementations retain their own licenses. Downloaded repositories and their dependencies are not committed here. The fetch command follows each upstream's default branch; exact historical benchmark environments and external weights are not bundled.
