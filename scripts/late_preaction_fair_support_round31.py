"""Original public-cache/verifier helpers plus the corrected late native gate."""
import json
from pathlib import Path
from scripts.single_tail_fair_budget_support import validate_public_inputs,official_verifier_evidence


def native_proof(manifest,configuration,launch=False):
    path=Path(manifest['required_native_canary'])
    proof=json.loads(path.read_text())if path.exists()else{}
    native=Path(manifest['native_source_snapshot']);source=Path(manifest['source_snapshot'])
    old=Path(manifest['original_Q36_source_snapshot'])
    backend=[p for folder in('power_agent','research')for p in(old/folder).rglob('*.py')]
    profiles=proof.get('physical_child_profiles')or[]
    clock=proof.get('original_deadline_and_bootstrap_clamp')or{}
    checks=dict(completed=proof.get('phase')=='completed',passed=proof.get('passed')is True,
        cleanup=proof.get('cleanup_complete')is True,actual_native_import=proof.get('native_import_validated')is True,
        zero_model=proof.get('real_model_API_calls')==0,no_hidden=proof.get('hidden_verifier_uploaded_or_executed')is False,
        same_Tmux=proof.get('same_live_Tmux_session')is True,
        chosen_seed=proof.get('selected_seed_equals_actual_proposal')is True,
        publication=proof.get('recorded_publication_complete')is True,
        all48_fixture_tokens=proof.get('returned_paid_tokens')==48,
        original_two_CPU_memory_slots=len(profiles)==2 and all(p['actual']['Memory']==2147483648
            and p['actual']['NanoCpus']==1000000000 for p in profiles),
        original510_clamp=clock.get('no_reset')is True and clock.get('absolute_deadline',0)-clock.get('protocol_entry',0)==510.,
        same_adapter_as_native=(source/'power_agent/shared_prefix_late_preaction_mh.py').read_bytes()==
            (native/'power_agent/shared_prefix_late_preaction_mh.py').read_bytes(),
        original77_backends=len(backend)==77 and all(p.read_bytes()==(source/p.relative_to(old)).read_bytes()for p in backend))
    if launch and not all(checks.values()):raise RuntimeError('Corrected late native proof not passed/cleaned: '+str(checks))
    return dict(path=str(path),ready=all(checks.values()),checks=checks,
        scope='Original cached c19 synthetic native lifecycle; no learned-scorer or actor-quality proof')
