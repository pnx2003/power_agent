"""Propose a public-contract repair conditioned on the unexecuted primary response."""
from power_agent.policy_transport_reasoned_judge import PolicyTransportReasonedJudge


REPAIR_PROPOSAL_PROTOCOL='''

Propose an alternative next terminal response at this SAME decision boundary.
The primary assistant response below has NOT executed. Compare the ORIGINAL task
contract against the actual observed terminal state and artifacts. Look for a
specific unmet requirement or an unsupported completion claim. If a repair is
needed, propose the smallest commands that repair it and check the result;
otherwise propose a valid confirmation. Preserve requested file contents,
interfaces and performance constraints exactly. Do not treat plans or claims as
observations. Use the same required response JSON schema; no tools run during
proposal generation.
UNEXECUTED PRIMARY ASSISTANT RESPONSE:
'''


class RepairConditionedOrdinalTransport(PolicyTransportReasonedJudge):
    def version(self):return '2026.10.11-research-original-completion-repair-conditioned1'

    def _sampling_target(self):
        return super()._sampling_target()+'; proposal additionally conditions on the primary response and requests a public-contract repair, arbitrary q(y|x), no MH density-cancellation claim'

    async def _generate_action_candidate(self,chat,prompt,seed,current=None):
        proposal_prompt=prompt+REPAIR_PROPOSAL_PROTOCOL+current.content
        response=await super()._generate_action_candidate(chat,proposal_prompt,seed,current)
        response.extra['proposal_conditions_on_primary_response']=True
        self._event('repair_conditioned_proposal_returned',primary_executed=False,
            candidate_tools_executed=0,proposal_conditions_on_primary_response=True,
            density_cancellation_claim=False,hidden_reward_used_online=False)
        return response
