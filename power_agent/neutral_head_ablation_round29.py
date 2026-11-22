"""Unlaunched scorer-free ablations of the frozen R26 initial-head protocol.

Load against the original Q36 fair-trial source. These arms use no learned
potential or outcomes. Selection seeds remain the original public-group law.
"""
import random

from power_agent.frozen_initial_head_single_tail import FrozenInitialHeadSingleTail
from scripts.prototype_round25_same_slot_single_tail import ScorerResult


class NeutralTwoHeadSingleTail(FrozenInitialHeadSingleTail):
    """Both capped paid heads, uniform other-index choice, one guide tail."""
    def __init__(self,*args,selector_mode='neutral_two_heads',**kwargs):
        if selector_mode!='neutral_two_heads':
            raise ValueError('Neutral ablation requires its declared selector mode')
        if kwargs.get('scorer_token_reserve',0)!=0:
            raise ValueError('Scorer-free arm has no scorer token reserve')
        super().__init__(*args,selector_mode='mh_other_kappa1',**kwargs)
        self.prototype_record.update(requested_selector_mode=selector_mode,
            learned_scorer_used=False,scorer_API_calls=0,
            ablation='Both original capped heads retained; frozen potential replaced by0')

    async def _score_heads(self,first,second,barrier):
        # The original other-index MH method consumes the same two selection
        # RNG draws. At score0 it accepts the other index with probability1.
        self.prototype_record['neutral_potential']=dict(
            secondary_minus_primary=0.,returned_tokens=0,encoder_calls=0)
        return ScorerResult(0.,0)


class UniformPreselectedSingleGuide(FrozenInitialHeadSingleTail):
    """Choose the decode-seed role before generation; run one uncapped guide.

No4096 first-head cap and no discarded head. The original two physical child
profiles/bootstrap remain unchanged, so this does not halve VM resources.
"""
    def __init__(self,*args,selector_mode='uniform_preselected_single_guide',
                 selection_seed=2026102601,**kwargs):
        if selector_mode!='uniform_preselected_single_guide':
            raise ValueError('Preselected guide requires its declared mode')
        rng=random.Random(selection_seed)
        anchor=rng.randrange(2)
        role=1-anchor
        # Consume the original neutral step's unused acceptance draw to make
        # the administrative randomization readback explicit, without calling
        # the model or pretending to execute a paid-pool MH transition.
        acceptance_draw=rng.random()
        primary_seed=int(kwargs['sampling_seed'])
        selected_seed=(primary_seed+role*104729)%(2**31-1)
        kwargs['sampling_seed']=selected_seed
        super().__init__(*args,selector_mode='full_guide',selection_seed=selection_seed,**kwargs)
        self.prototype_record.update(requested_selector_mode=selector_mode,
            selection=dict(kind='uniform_other_index_chosen_before_generation',
                anchor=anchor,chosen_role=role,selection_seed=selection_seed,
                unused_original_acceptance_draw=acceptance_draw),
            primary_decode_seed=primary_seed,actual_decode_seed=selected_seed,
            learned_scorer_used=False,scorer_API_calls=0,
            first_head_cap=None,unused_generated_heads=0,
            physical_slot_policy='Original parent pause and both child profiles; onlyslot0 executes the selected-seed guide',
            ablation='Uncapped full-guide mixture over the two original decode-seed roles')
