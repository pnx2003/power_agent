"""Thin entry points to author code, with explicit component/full-method scope."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / 'third_party/paper_baselines_round400'


def gwa_entropy_drive():
    """Author's exact semantic-entropy sampler, not the full GWA agent swarm.

    Feed real thought embeddings to update(); call compute_T_gen() before
    generation. No text-overlap substitute for embeddings is introduced.
    Numpy RNG seeding belongs to the experiment runner, as in upstream.
    """
    spec = importlib.util.spec_from_file_location('gwa_author_entropy_drive', ROOT / 'GWA/entropy_drive.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EntropyDrive()


def calibrate_sentinel(healthy_train_and_calibration_traces, *, seed=111):
    """Author deployment-calibration pipeline, not a rule-based surrogate.

    Inputs must be disjoint healthy runs from this exact model/temperature/
    tool protocol, excluded from reported evaluation. Author minimum sample
    size and held-out false-alarm calibration are preserved unchanged.
    """
    sys.path.insert(0, str(ROOT / 'sentinel'))
    from derail.telemetry.adapter import episode_from_trace
    from derail.monitor.deployment_calibration import calibrate
    episodes = [episode_from_trace(trace, episode_id=f'calibration-{i}',
                                  use_sentence_transformers=False)
                for i, trace in enumerate(healthy_train_and_calibration_traces)]
    return calibrate(episodes, seed=seed)


class SentinelStream:
    """Author's e/m ESN-CUSUM detector. Environment rollback is host-owned."""
    def __init__(self, calibration):
        sys.path.insert(0, str(ROOT / 'sentinel'))
        from derail.telemetry.adapter import step_signal
        self.signal = step_signal
        self.calibration = calibration
        self.calibration.monitor.start_episode()

    def observe(self, public_step):
        score = float(self.calibration.monitor.score_step(self.signal(public_step, False)))
        return dict(score=score, threshold=self.calibration.theta,
                    alarm=score > self.calibration.theta)
