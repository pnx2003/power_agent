"""Original task/cache helpers and the once actual synthetic-native proof."""
import json
from pathlib import Path
from scripts.single_tail_fair_budget_support import validate_public_inputs,official_verifier_evidence


def native_proof(manifest,configuration,launch=False):
    path=Path(manifest['required_native_canary']);proof=json.loads(path.read_text())
    source=Path(manifest['source_snapshot']);native=Path(manifest['native_source_snapshot'])
    old=Path(manifest['original_Q36_source_snapshot'])
    files=[p for folder in('power_agent','research')for p in(old/folder).rglob('*.py')]
    expected=(native/'power_agent/prefix128_pair_judge_round36.py').read_text().replace(
        "proposed=copy.deepcopy(short);proposed['seed']=original['seed']+104729",
        "proposed=copy.deepcopy(short);proposed['seed']=(self._sampling_seed+self._action_generation_serial*1009+17)%(2**31-1)")
    expected=expected.replace(
        'def __init__(self,*args,pair_judge_presentation_seed=2026103602,pair_judge_selection_seed=2026103601,**kwargs):',
        "def __init__(self,*args,pair_judge_presentation_seed=2026103602,pair_judge_selection_seed=2026103601,prefix_variant='pair_mh',**kwargs):\n        if prefix_variant not in('pair_mh','same_paid_neutral'):raise ValueError('Unknown fixed prefix arm')\n        self._prefix_variant=prefix_variant")
    expected=expected.replace(
        'ratio=scores.proposal-scores.primary;log_u=math.log(max(self._late_selection_rng.random(),1e-300))',
        "effective=scores if self._prefix_variant=='pair_mh'else LocalActionPotentials(0.,0.)\n                ratio=effective.proposal-effective.primary;log_u=math.log(max(self._late_selection_rng.random(),1e-300))")
    expected=expected.replace(
        'record.update(log_ratio=ratio,log_uniform=log_u,accepted=accepted)',
        'record.update(log_ratio=ratio,log_uniform=log_u,accepted=accepted,\n                    variant=self._prefix_variant,raw_potentials=[scores.primary,scores.proposal],\n                    effective_potentials=[effective.primary,effective.proposal])')
    expected=expected.replace(
        'selected_prefix_IDs=list(selected.completion_token_ids or[]),tools_executed_for_prefixes=0)',
        'selected_prefix_IDs=list(selected.completion_token_ids or[]),tools_executed_for_prefixes=0,\n            primary_prefix_IDs=list(primary.completion_token_ids or[]),\n            proposal_prefix_IDs=list(proposal.completion_token_ids or[])if proposal is not None else None)')
    profiles=proof.get('physical_child_profiles')or[];clock=proof.get('original_deadline_and_bootstrap_clamp')or{}
    checks=dict(passed=proof.get('passed')is True,completed=proof.get('phase')=='completed',
        cleanup=proof.get('cleanup_complete')is True,exact_cached_import=proof.get('native_import_validated')is True,
        actual_6native_turns=proof.get('retained_native_turns')==6,same_Tmux=proof.get('same_live_Tmux_session')is True,
        publication=proof.get('recorded_publication_complete')is True,selected_seed_flag=proof.get('selected_seed_equals_actual_proposal')is True,
        no_candidate_tools=proof.get('candidate_tool_executions')==0,zero_real_model=proof.get('real_model_API_calls')==0,
        no_hidden_verifier=proof.get('hidden_verifier_uploaded_or_executed')is False,
        native_paid_usage=proof.get('returned_paid_tokens')==proof.get('actual_context_output')==697,
        original_CPU_memory=len(profiles)==2 and all(p['actual']['Memory']==2147483648 and p['actual']['NanoCpus']==1000000000 for p in profiles),
        original510clock=clock.get('absolute_deadline',0)-clock.get('protocol_entry',0)==510. and clock.get('no_reset')is True,
        exact_actor_except_registered_proposal_seed_and_effective_potentials=expected==(source/'power_agent/prefix128_pair_judge_round36.py').read_text(),
        original77=len(files)==77 and all(p.read_bytes()==(source/p.relative_to(old)).read_bytes()for p in files))
    ready=all(checks.values())
    if launch and not ready:raise RuntimeError('Actual prefix128 native lifecycle/source proof not ready: '+str(checks))
    return dict(path=str(path),ready=ready,checks=checks,
        explicit_proposal_seed_pre_actor_revision=True,
        seed_revision_offline_proof=manifest['protocol_seed_offline_proof'],
        scope='Actual c19 native lifecycle uses preserved feasibility proposal seed and MH winner. Registered seed correction and same-paid effective-potential toggle independently offline validated; no new native hook/resource/timer difference. Native canary did not measure new numeric seed or neutral arm. No model-q or task quality proof.')
