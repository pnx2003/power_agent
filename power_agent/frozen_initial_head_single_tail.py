"""Initial-head selector adapter; actor policy and encoder weights stay frozen."""
import json
import math
import time
from datetime import datetime,timezone

from scripts.frozen_initial_head_potential_client import async_request_score,DEFAULT_SOCKET
from scripts.prototype_round25_same_slot_single_tail import SameSlotSingleTailPrototype,ScorerResult


class FrozenInitialHeadSingleTail(SameSlotSingleTailPrototype):
    def __init__(self,*args,selector_mode='argmax',scorer_socket=DEFAULT_SOCKET,
                 scorer_timeout_seconds=30.,**kwargs):
        self._selector_model=kwargs.get('model_name')
        self._scorer_socket=scorer_socket
        self._scorer_timeout_seconds=float(scorer_timeout_seconds)
        self._other_index_proposal=selector_mode=='mh_other_kappa1'
        scorer=None if selector_mode=='full_guide' else self._score_heads
        native_mode='mh_kappa1' if self._other_index_proposal else selector_mode
        super().__init__(*args,prototype_mode=native_mode,injected_scorer=scorer,**kwargs)
        self.prototype_record['requested_selector_mode']=selector_mode
        if self._selector_model is None:self._selector_model=self._llm.model_name

    async def _score_heads(self,first,second,barrier):
        context=self._scorer_initial_context
        heads=[dict(content=h['response'].content,
                    reasoning_content=h['response'].reasoning_content,
                    paid_returned_tokens=h['paid_returned_tokens'])for h in (first,second)]
        try:
            result=await async_request_score(dict(model=self._selector_model,
                root_messages=context['root_messages'],root_prompt=context['root_prompt'],
                heads=heads,total_token_limit=barrier['original_token_limit'],
                request_id=str(self.logs_dir)),self._scorer_socket,self._scorer_timeout_seconds)
        except Exception as error:
            self.prototype_record['frozen_scorer_error']=dict(
                type=type(error).__name__,message=str(error))
            self._save_selector_record()
            raise
        self.prototype_record['frozen_scorer']=result
        self._save_selector_record()
        return ScorerResult(score=result['secondary_minus_primary'],
                            returned_tokens=result['returned_tokens'])

    async def _choose(self):
        if not self._other_index_proposal:return await super()._choose()
        ledger=self._paid_ledger
        barrier=dict(original_token_limit=ledger.limit,prefix_used_tokens=ledger.prefix,
            common_remaining_tokens=ledger.limit-ledger.used,
            common_remaining_seconds=max(0.,self._sampling_deadline-self._clock()),
            head_cap=ledger.head_cap,absolute_deadline=self._sampling_deadline)
        result=await self._score_heads(self._gate.heads[0],self._gate.heads[1],barrier)
        if not math.isfinite(result.score):raise ValueError('Nonfinite frozen potential')
        ledger.charge(result.returned_tokens,scorer=True)
        initial=self._selection_rng.randrange(2)
        proposal=1-initial  # q01=q10=1; symmetric two-state MH proposal.
        ratio=(proposal-initial)*result.score
        log_uniform=math.log(max(self._selection_rng.random(),1e-300))
        accepted=log_uniform<min(0.,ratio)
        chosen=proposal if accepted else initial
        ledger.selected=chosen
        remaining=ledger.limit-ledger.used
        self._prototype_workers[chosen].returned_budget.select(remaining)
        self.prototype_record.update(selection=dict(kind='one_uniform_anchor_other_index_MH_step',
            kappa=1,initial=initial,proposal=proposal,score=result.score,log_ratio=ratio,
            log_uniform=log_uniform,accepted=accepted),selected_role=chosen,
            barrier_before_scorer=barrier,remaining_tokens_at_selection=remaining)
        self._gate.choice.set_result(chosen)
        return chosen

    def _save_selector_record(self):
        self.logs_dir.parent.joinpath('single-tail-selection.json').write_text(
            json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),
                            **self.prototype_record),ensure_ascii=False,indent=2)+'\n')

    async def _sample_cumulative(self,root_prompt,chat):
        try:return await super()._sample_cumulative(root_prompt,chat)
        finally:
            self.prototype_record['sampling_finished_at']=datetime.now(timezone.utc).isoformat()
            self._save_selector_record()
