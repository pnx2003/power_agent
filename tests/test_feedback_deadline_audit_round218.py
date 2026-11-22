from copy import deepcopy

import pytest

from scripts import audit_screen_feedback_round206 as code
from scripts import audit_native_feedback_screen_round215 as native


@pytest.mark.parametrize('audit', [code, native])
def test_preserved_final_action_has_no_consumed_next_policy(audit):
    samples = [dict(sample_id=84), dict(sample_id=85, action_interrupted=True,
        timestamp='2026-10-17T08:11:29.221343+00:00')]
    modes = [dict(sample_id=84)]
    events = [dict(event='sampling_interrupted', reason='TimeoutError',
        timestamp='2026-10-17T08:11:29.217438+00:00'),
        dict(event='execution_interrupted_kept_live', sample_id=85,
        timestamp='2026-10-17T08:11:29.219619+00:00')]
    requests = [dict(at='2026-10-17T08:11:22.521114+00:00')]
    def check(s=samples, m=modes, e=events, r=requests, stop='TimeoutError', charged=True):
        return audit.unconsumed_deadline_observation(s, m, e, r, stop, charged)
    assert check() == dict(sample_id=85, reason='TimeoutError',
                           subsequent_requests=0, transition_applied=False)
    assert check(stop='terminal') is None
    assert check(charged=False) is None
    assert check(e=events[:1]) is None
    assert check(r=requests + [dict(at='2026-10-17T08:11:30+00:00')]) is None
    missing_intermediate = deepcopy(samples)
    missing_intermediate.insert(0, dict(sample_id=83))
    assert check(s=missing_intermediate, m=[dict(sample_id=83), dict(sample_id=85)]) is None
    ordinary = deepcopy(samples)
    ordinary[-1]['action_interrupted'] = False
    assert check(s=ordinary) is None
