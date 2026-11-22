"""Offline evidence check for a rejected v20 candidate; never executes its commands.

The discarded container's CSV is unavailable. Reconstruct only the scored D
column from logged fit parameters, sampling code, seed, and visible CSV rows.
This is not a remote verifier reward and must not be merged into benchmark scores.
Run with /usr/bin/python3 (NumPy and SciPy are installed there).
"""

import csv
import io
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import kstest


ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / (
    "jobs/artifact-mcmc-power-v20-affected-20260911/"
    "bn-fit-modify__QESdv8w/agent/cumulative_mcmc_events.jsonl"
)


def main():
    samples = {}
    decision = None
    with EVENTS.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "sample" and event["sample_id"] in (84, 85, 86, 88):
                samples[event["sample_id"]] = event
            if (event["event"] == "proposal" and event["stage"] == 6
                    and event["iteration"] == 0):
                decision = event
    assert decision is not None and not decision["accepted"]
    assert decision["proposed_sample_ids"][-1] == 88 and samples[88]["terminal"]

    output = samples[84]["observation"]
    output = output[output.rfind("Columns:"):]

    def parameters(node, kind):
        pattern = rf"  {node}: {kind}\s+params: (.*?)(?=\n  [UYRDM]: |\n===)"
        return re.search(pattern, output, re.S).group(1).replace("\n", "")

    def scalar(text, key):
        return float(re.search(rf"'{key}': np.float64\(([^)]+)\)", text).group(1))

    u_params, d_params = parameters("U", "intercept"), parameters("D", "linear")
    u_mean, u_var = scalar(u_params, "mean"), scalar(u_params, "var")
    intercept, noise_var = scalar(d_params, "intercept"), scalar(d_params, "noise_var")
    rounded_slope = float(re.search(r"'slopes': array\(\[\s*([^,]+),", d_params).group(1))

    observation = samples[86]["observation"]
    raw_rows = observation[observation.index("U,Y,R,D,M\n"):].split("\n...")[0]
    visible = list(csv.DictReader(io.StringIO(raw_rows)))

    def edges(filename):
        raw = observation.split(f"=== {filename} ===\n", 1)[1].split("root@", 1)[0]
        return {(row["from"], row["to"]) for row in csv.DictReader(io.StringIO(raw))}

    expected_edges = {("U", "M"), ("U", "Y"), ("U", "D"),
                      ("U", "R"), ("Y", "D"), ("R", "M")}
    learned_matches = edges("learned_dag.csv") == expected_edges
    intervention_matches = edges("intervened_dag.csv") == expected_edges - {("U", "Y")}
    assert learned_matches and intervention_matches
    assert "10001 /app/final_bn_sample.csv" in observation

    # sample 85 resets the legacy NumPy RNG to 42. R consumes the second batch
    # of Gaussian draws; Y is constant and consumes no randomness.
    rng = np.random.RandomState(42)
    u = rng.normal(u_mean, math.sqrt(u_var), 10000)
    rng.normal(size=10000)
    noise = rng.normal(size=10000)
    rounded_d = intercept + rounded_slope * u + math.sqrt(noise_var) * noise

    # The slope's array representation is rounded. Recover full precision from
    # one visible row, then independently check all remaining visible rows.
    slope = ((float(visible[0]["D"]) - intercept - math.sqrt(noise_var) * noise[0])
             / float(visible[0]["U"]))
    d = intercept + slope * u + math.sqrt(noise_var) * noise
    row_error = max(abs(d[i] - float(row["D"])) for i, row in enumerate(visible) if i)
    assert row_error < 1e-10
    assert all(abs(u[i] - float(row["U"])) < 1e-10 for i, row in enumerate(visible))

    # These reference values and the threshold are from the task's unchanged
    # tests/test_outputs.py:test_sampled_data, used only for this offline audit.
    reference_mean = -12.2965135 + 0.5495886 * 50.47989
    reference_std = math.sqrt(0.5495886**2 * 10.68515**2 + 14.0916**2)
    p_value = float(kstest(d, "norm", args=(reference_mean, reference_std)).pvalue)
    rounded_p = float(kstest(rounded_d, "norm", args=(reference_mean, reference_std)).pvalue)
    assert min(p_value, rounded_p) >= 0.001
    print(json.dumps({
        "evidence": "logged outputs plus reconstructed D column, not remote verifier",
        "events": str(EVENTS), "candidate_terminal_sample": 88,
        "learned_edges_match": learned_matches,
        "intervened_edges_match": intervention_matches,
        "logged_csv_rows_including_header": 10001,
        "reconstruction_independent_visible_rows": len(visible) - 1,
        "visible_rows_max_abs_error": row_error,
        "reconstructed_KS_p": p_value, "rounded_parameters_KS_p": rounded_p,
        "required_KS_p": 0.001,
        "log_acceptance_ratio": decision["log_acceptance_ratio"],
        "acceptance_probability": math.exp(decision["log_acceptance_ratio"]),
        "remote_candidate_reward": None,
    }, indent=2))


if __name__ == "__main__":
    main()
