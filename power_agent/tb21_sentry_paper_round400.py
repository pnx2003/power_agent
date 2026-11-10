"""Official Sentry algorithm on the existing official TerminalBench runner.

All auxiliary generations share the actor's returned-token and time budget.
The task agent uses fixed T=.7; our typed sampling recovery is not involved.
"""
import json
from pathlib import Path

from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent, CodeRecipeLLM
from power_agent.native_request_slots_round348 import native_request_slot
from power_agent.sentry_paper_round400 import Cycle, Playbook, Sentry


SCHEMA = {
    'type': 'object', 'required': ['analysis', 'plan', 'commands'],
    'properties': {
        'analysis': {'type': 'string'}, 'plan': {'type': 'string'},
        'commands': {'type': 'array', 'items': {'type': 'object',
            'required': ['keystrokes', 'duration'], 'properties': {
                'keystrokes': {'type': 'string'}, 'duration': {'type': 'number'}}}},
        'task_complete': {'type': 'boolean'},
    },
}


class SentryTerminalLLM(CodeRecipeLLM):
    async def _post_generate(self, payload):
        self.sentry_request_ordinal += 1
        params = dict(payload['sampling_params'], sampling_seed=(
            self.sentry_seed * 1000003 + self.sentry_request_ordinal) % 2147483647)
        return await super()._post_generate(dict(payload, sampling_params=params))

    async def continue_action_response(self, **kwargs):
        # Guidance is local to this reply, including its continuation blocks.
        # It never becomes a persistent copy of the complete playbook.
        if not kwargs['prefix_token_ids']:
            self.sentry_reply_guidance = self.sentry_next_guidance
            self.sentry_next_guidance = None
        current = dict(kwargs)
        if self.sentry_reply_guidance:
            current['prompt'] += '\n\n' + self.sentry_reply_guidance
        while True:
            response = await super().continue_action_response(**current)
            if (response.extra or {}).get('generation_status') != 'complete':
                return response
            parsed = self._action_parser.parse_response(response.content)
            if not parsed.error:
                return response
            guidance = await self.sentry.hard_repair(response.content, str(parsed.error))
            # No invalid command has executed. Start a fresh actor response,
            # charging every rejected generation to the existing total budget.
            current = dict(kwargs, prompt=kwargs['prompt'] + '\n\n' + guidance,
                           prefix_token_ids=[], prefix_base_logprobs=[],
                           prefix_proposal_logprobs=[])
            if 'prefix_target_logprobs' in current:
                current['prefix_target_logprobs'] = []
            current['max_new_tokens'] = self.returned_budget.allowance(self.max_tokens)
            if current['max_new_tokens'] <= 0:
                raise RuntimeError('Sentry exhausted the shared output budget during hard repair')
            self.sentry_reply_guidance = guidance


class SentryTerminalAgent(CodeRecipeAgent):
    LLM_CLASS = SentryTerminalLLM

    def __init__(self, *args, sentry_playbook_path=None, registered_policy=None, **kwargs):
        super().__init__(*args, experiment_arm='code_recipe', **kwargs)
        self.sentry_playbook_path = sentry_playbook_path
        self._llm.sentry_seed = int(kwargs.get('sampling_seed', 111))
        self._llm.sentry_request_ordinal = 0
        self._proposal_temperature = self._incumbent_temperature = .7
        self._llm.proposal_temperature = .7
        # Unfiltered decoding avoids the top-64 filtered-mass estimator.
        self._llm.enable_code_recipe = False
        self._llm.recipe_parameters = dict(temperature=.7, presence_penalty=0., top_p=1., top_k=-1)
        self._llm.sentry_next_guidance = self._llm.sentry_reply_guidance = None

    async def run(self, instruction, environment, context):
        if not self.sentry_playbook_path:
            raise ValueError('Provide a benchmark/model/seed-specific sentry_playbook_path')
        llm = self._llm

        def emit(event):
            with (self.logs_dir / 'sentry_paper_round400.jsonl').open('a') as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')

        async def call(payload, component):
            cap = llm.returned_budget.allowance(4096)
            if cap <= 0:
                raise RuntimeError('Sentry auxiliary call exhausted the shared output budget')
            body = dict(payload, model=llm.model_name, max_tokens=cap)
            async with native_request_slot(llm.api_base, 'sentry:' + component, llm.sentry.turn):
                response = await llm._client.post(llm.api_base + '/v1/chat/completions',
                                                json=body, timeout=180)
                response.raise_for_status()
                data = response.json()
            llm.returned_budget.charge(data['usage']['completion_tokens'])
            return data

        llm.sentry = Sentry(instruction, SCHEMA, Playbook(self.sentry_playbook_path), call, emit)
        try:
            return await super().run(instruction, environment, context)
        finally:
            await llm.sentry.finalize()
            context.metadata['sentry_paper_round400'] = dict(
                implementation='official_author_code_with_harness_adapter',
                paper='https://arxiv.org/abs/2610.02994', window=5, verification_horizon=10,
                retrieval_k=5, actor_temperature=.7, auxiliary_temperature=0.,
                auxiliary_max_tokens=4096, auxiliary_output_charged=True,
                playbook_path=str(Path(self.sentry_playbook_path)),
                early_end_policy='author_finalize_discards_incomplete_H_step_verification',
                typed_sampling_recovery=False)

    async def _advance_turn_in_branch(self, turn, session, pending_completion, **kwargs):
        result = await super()._advance_turn_in_branch(turn, session, pending_completion, **kwargs)
        if (not getattr(self, '_publishing', False) and kwargs.get('record_transition', True)
                and session is self._incumbent_session):
            guidance = await self._llm.sentry.observe(Cycle(
                reasoning=turn.analysis + '\n' + turn.plan,
                action=[c.keystrokes for c in turn.commands], observation=turn.terminal_output),
                terminal=bool(result[2]))
            if guidance:
                observation, pending, terminal = result
                turn.response.extra['sentry_transition'] = dict(
                    observation_without_guidance=observation, guidance=guidance)
                observation += '\n\n' + guidance
                turn.observation = observation
                result = observation, pending, terminal
        return result

    async def _handle_llm_interaction(self, chat, prompt, original_instruction='', session=None):
        # Terminus2 reconstructs observations directly while publishing; it
        # does not call _transition_after_turn. Restore the recorded Sentry
        # suffix only after verifying the unaugmented public observation.
        if self._publishing and self._publish_index:
            previous = self._selected_state.turns[self._publish_index - 1]
            transition = (previous.response.extra or {}).get('sentry_transition')
            if transition:
                if not self._prompts_equivalent(
                        transition['observation_without_guidance'], prompt):
                    raise RuntimeError('Sentry publication changed the public observation')
                prompt = previous.observation
                self._trajectory_steps[-1].observation.results[0].content = prompt
        return await super()._handle_llm_interaction(chat, prompt, original_instruction, session)
