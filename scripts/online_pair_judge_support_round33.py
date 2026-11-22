"""R31 native lifecycle proof plus exact, acceptance-only administrative diff."""
import json
from pathlib import Path
from scripts.single_tail_fair_budget_support import validate_public_inputs,official_verifier_evidence


def revised_adapter(original):
    edits=[
        ('def __init__(self, *args, injected_scorer=None, action_proposal_tokens=2048,',
         'def __init__(self, *args, injected_scorer=None, selection_rng=None, action_proposal_tokens=2048,'),
        ('        self._late_scorer=injected_scorer\n',
         '        self._late_scorer=injected_scorer\n        self._late_selection_rng=selection_rng\n'),
        ('        log_uniform=math.log(max(self._rng.random(),1e-300))',
         '        acceptance_rng=self._late_selection_rng if self._late_selection_rng is not None else self._rng\n        log_uniform=math.log(max(acceptance_rng.random(),1e-300))'),
        ('            primary_tokens=len(current.completion_token_ids or []),proposal_tokens=output,\n',
         "            primary_tokens=len(current.completion_token_ids or []),proposal_tokens=output,\n            acceptance_rng_stream='separate_optional'if self._late_selection_rng is not None else'original_actor',\n")]
    for before,after in edits:
        if original.count(before)!=1:raise RuntimeError('Native adapter acceptance-diff context changed')
        original=original.replace(before,after)
    return original


def native_proof(manifest,configuration,launch=False):
    from scripts.late_preaction_fair_support_round31 import native_proof as original_proof
    result=original_proof(manifest,configuration,launch=False)
    source=Path(manifest['source_snapshot']);native=Path(manifest['native_source_snapshot'])
    expected=revised_adapter((native/'power_agent/shared_prefix_late_preaction_mh.py').read_text())
    checks=result['checks'];checks.pop('same_adapter_as_native')
    checks['same_adapter_except_explicit_acceptance_rng']=expected==(source/'power_agent/shared_prefix_late_preaction_mh.py').read_text()
    result.update(ready=all(checks.values()),scope='Existing R31 actual native lifecycle/profile/clock proof reused; exact adapter diff only optional acceptance RNG and its event. No new native environment or generation hooks.')
    if launch and not result['ready']:raise RuntimeError('R33 native mechanics/explicit acceptance-only source diff unproved')
    return result
