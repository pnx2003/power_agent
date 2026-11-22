"""Prototype current-state critique using a public suffix, with full actor history."""
from types import SimpleNamespace

from power_agent.public_rrm_feedback_guide import PublicRRMFeedbackGuide

CURRENT_STATE_INSTRUCTION='''
The agent is about to make a final completion decision. Assess the CURRENT
deliverables against the original task using the latest actual tool observations.
An earlier error that was subsequently fixed is not a current defect. Identify
only a still-unmet obligation or a harmful next action supported by the visible
evidence; do not ask the agent to undo a verified repair. Use the same three
output blocks. The score concerns the currently demonstrated fulfillment and
the latest reasoning, rather than penalizing the cost of recovered old errors.
'''


class CurrentStateRRMFeedbackGuide(PublicRRMFeedbackGuide):
    def __init__(self,*args,critic_suffix_messages=4,**kwargs):
        super().__init__(*args,**kwargs)
        self._critic_suffix_messages=int(critic_suffix_messages)
        self._rrm_prompt+=CURRENT_STATE_INSTRUCTION

    def version(self):return '2026.10.11-research-current-state-rrm-feedback-prototype1'

    def _sampling_target(self):
        return 'one current-state public-suffix RRM feedback proposal with full guided actor continuation; omitted history is not assumed sufficient or Markov; no calibrated-Q or MH posterior claim'

    def _rrm_messages(self,chat,prompt):
        recent=chat.messages[-self._critic_suffix_messages:]
        self._event('current_state_rrm_context',full_actor_public_messages=len(chat.messages),
            critic_suffix_public_messages=len(recent),
            older_critic_messages_omitted=len(chat.messages)-len(recent),
            original_task_preserved=True,full_actor_history_changed=False,
            omitted_history_assumed_sufficient=False,hidden_reward_used_online=False)
        return super()._rrm_messages(SimpleNamespace(messages=recent),prompt)
