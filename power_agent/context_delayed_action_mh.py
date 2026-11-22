"""Future-success critic observes the exact public continuation conversation."""
import json
from types import SimpleNamespace

from power_agent.delayed_component_action_mh import DelayedComponentActionMH


def continuation_value_prompt(task,history,prompt,assistant,commands,complete,resources,model):
    payload=dict(task=task,public_actor_history_before_decision=history,
        current_user_input=prompt,
        chosen_assistant_message_if_selected=assistant,
        proposed_unexecuted_action=dict(commands=[dict(keystrokes=c.keystrokes,duration=c.duration_sec) for c in commands],task_complete=complete),
        resources_frozen_before_candidate_generation=resources,
        future_policy=dict(model=model,temperature=1.,experience_in_actor_prompt=False,MH=False),
        action_execution_status='Neither proposed action has executed. Commands and plans are intentions, not observations.')
    return ('<|im_start|>system\nEstimate the probability that the ORIGINAL terminal '
        'agent will satisfy ALL original task requirements if the chosen assistant '
        'message is committed, its commands are executed, and the original model '
        'then continues from that conversation and the real environment feedback. '
        'Consider the exact task contract, observed terminal state, analysis and '
        'plan, remaining resources and the future original policy. No candidate '
        'tools have run. Do not treat a plan, command text or completion claim as '
        'evidence that it worked. Choose A for likely eventual success or B for '
        'likely failure. Output only A or B.\n<|im_end|>\n<|im_start|>user\n'
        +json.dumps(payload,ensure_ascii=False)
        +'\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n')


class ContextDelayedActionMH(DelayedComponentActionMH):
    def version(self):return '2026.10.11-research-context-delayed-action-mh1'

    def _action_value_state(self,state,chat,prompt,response,action):
        assistant=dict(role='assistant',content=response.content)
        if getattr(chat,'_interleaved_thinking',False) and response.reasoning_content:
            assistant['reasoning_content']=response.reasoning_content
        return SimpleNamespace(turns=state.turns,commands=action[0],complete=action[1],
            public_history=[dict(message) for message in chat.messages],
            current_prompt=prompt,chosen_assistant=assistant)

    def _value_prompt(self,state):
        return continuation_value_prompt(self._task_instruction,state.public_history,
            state.current_prompt,state.chosen_assistant,state.commands,state.complete,
            self._action_frozen_resources,self._llm.model_name)
