"""Thin frozen local-potential scorer binding; no action or guide policy changes."""
from scripts.frozen_preact4_potential_client_round31 import async_request_preact4_score,DEFAULT_SOCKET
from power_agent.shared_prefix_late_preaction_mh import SharedPrefixLatePreActionMH,LocalActionPotentials
from scripts.prototype_round25_same_slot_single_tail import SameSlotSingleTailPrototype


class FrozenLatePreActionMH(SharedPrefixLatePreActionMH):
    def __init__(self,*args,scorer_socket=DEFAULT_SOCKET,scorer_timeout_seconds=15.,**kwargs):
        self._late_scorer_socket=scorer_socket
        self._late_scorer_timeout=float(scorer_timeout_seconds)
        self._late_encoder_results=[]
        super().__init__(*args,injected_scorer=self._score_local_pair,**kwargs)

    async def _score_local_pair(self,payload):
        # Only these allowlisted causal fields are transmitted to the encoder.
        wire=dict(instruction=payload['instruction'],
            public_history_for_renderer=payload['public_history_for_renderer'],
            candidates=[dict(canonical_head=c['canonical_head'])for c in payload['candidates']],
            request_id=str(self.logs_dir))
        result=await async_request_preact4_score(wire,self._late_scorer_socket,self._late_scorer_timeout)
        self._late_encoder_results.append(result)
        if result['returned_tokens']!=0:
            raise ValueError('Fixed local encoder must not generate actor completion tokens')
        return LocalActionPotentials(primary=result['potentials'][0],proposal=result['potentials'][1])

    async def _search_saved(self,*args,**kwargs):
        # Preserve the original full-guide first dirty action error handling.
        try:return await super()._search_saved(*args,**kwargs)
        except BaseException as error:
            SameSlotSingleTailPrototype._publish_first_interrupted_action(self,error)
            raise
