"""Native thought and complete-action q0 independence MH with an 80k reply cap."""
from dataclasses import replace
import math

from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
from harbor.models.metric import UsageInfo
from power_agent.semantic_repair_sampling_round77 import SemanticRepairLLM, VerifiedRecoveryMemory
from power_agent.tb21_completion_aware_round68 import CompletionAwareLLM, CompletionAwareTB21Agent
from power_agent.tb21_local_sampling_round61 import LocalPrefixLLM
from research.sampling.power_sampling import _Usage


class FullActionSemanticLLM(CompletionAwareLLM):
    classification_ids = SemanticRepairLLM.classification_ids
    _candidate_potential = SemanticRepairLLM._candidate_potential

    def __init__(self, *args, full_action_mh=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.full_action_mh = bool(full_action_mh)
        self.base_tokenizer = self.tokenizer
        self.repair_feedback = ''
        self.repair_cases = []
        self.semantic_score_records = []
        self.full_action_score_records = []
        self.action_calls = 0
        self._action_parser = TerminusJSONPlainParser()

    async def _response_potential(self, cases, response, usage):
        parsed = self._action_parser.parse_response(response.content)
        complete = response.extra['generation_status'] == 'complete' and not parsed.error
        commands = [c.keystrokes for c in parsed.commands] if complete else []
        text = '\n'.join(commands)
        if not text.strip():
            value = 0.
            score_index = None
        else:
            action_ids = self.base_tokenizer.encode(text, add_special_tokens=False).ids
            value = await self._candidate_potential(cases, action_ids, usage)
            score_index = len(self.semantic_score_records)-1
        self.full_action_score_records.append(dict(
            native_response_ids=list(response.completion_token_ids),
            complete_action=complete, command_count=len(commands), B=value,
            semantic_score_index=score_index, parsed_commands_scored_in_full=bool(text.strip()),
            incomplete_response_potential_zero=not complete,
            thought_part_of_q0_candidate=True, unseen_tail_assumed=False))
        return value

    async def continue_action_response(self, **kwargs):
        native = super(LocalPrefixLLM, self).continue_action_response
        fresh = not kwargs['prefix_token_ids']
        if fresh:
            self.action_calls += 1
        cases = list(self.repair_cases)
        cap = min(kwargs['max_new_tokens'], self.max_tokens)
        remaining = self.returned_budget.limit-self.returned_budget.used
        enabled = (self.full_action_mh and fresh and bool(cases)
                   and not self.completion_confirmation_mode and remaining >= 2*cap)
        if not enabled:
            return await native(**kwargs)
        # Same context and stopping cap are fixed before either q0 draw. Native
        # thought is part of each draw; no injected closing tag or short window.
        draw = dict(kwargs, max_new_tokens=cap)
        primary = await native(**draw)
        proposal = await native(**dict(draw, seed=(kwargs['seed']+104729) % (2**31-1)))
        if primary.prompt_token_ids != proposal.prompt_token_ids:
            raise RuntimeError('Independent q0 candidates have different native contexts')
        scores = _Usage()
        old_B = await self._response_potential(cases, primary, scores)
        new_B = await self._response_potential(cases, proposal, scores)
        log_accept = min(0., 2*(new_B-old_B))
        log_uniform = math.log(max(self.local_rng.random(), 1e-300))
        accepted = log_uniform < log_accept
        chosen = proposal if accepted else primary
        record = dict(generation=self.action_calls, width=cap, accepted=accepted,
            log_accept=log_accept, log_uniform=log_uniform,
            primary_ids=primary.completion_token_ids, proposal_ids=proposal.completion_token_ids,
            primary_log_p0=math.fsum(primary.extra['dual_logprobs']['proposal_logprobs']),
            proposal_log_p0=math.fsum(proposal.extra['dual_logprobs']['proposal_logprobs']),
            primary_B=old_B, proposal_B=new_B, potential_weight=2.,
            target='q0(native complete reply including thought, or cap-stopped prefix)*exp(2B(parsed full commands))',
            independent_proposal='q0 with same pre-draw stopping cap and context',
            primary_status=primary.extra['generation_status'], proposal_status=proposal.extra['generation_status'],
            primary_native_tokens=len(primary.completion_token_ids),
            proposal_native_tokens=len(proposal.completion_token_ids),
            fixed_bounded_thought=False, candidate_tools_executed=0,
            score_requests=scores.base_score_requests, score_input_tokens=scores.prompt_tokens,
            score_seconds=scores.base_score_time_sec,
            cases=[dict(task_name=c['task_name'], error_classes=c['error_classes']) for c in cases],
            q0_density_cancels=True, finite_update_not_exact_sample=True,
            potential_not_success_probability=True, incomplete_response_B_zero=True)
        self.local_records.append(record)
        usage = UsageInfo(prompt_tokens=scores.prompt_tokens+primary.usage.prompt_tokens+proposal.usage.prompt_tokens,
            completion_tokens=scores.completion_tokens+primary.usage.completion_tokens+proposal.usage.completion_tokens,
            cache_tokens=scores.cache_tokens+(primary.usage.cache_tokens or 0)+(proposal.usage.cache_tokens or 0), cost_usd=0.)
        return replace(chosen, usage=usage, extra=dict(chosen.extra, full_action_mh=record))


class FullActionSemanticTB21Agent(CompletionAwareTB21Agent):
    LLM_CLASS = FullActionSemanticLLM

    def __init__(self, *args, experiment_arm='full_semantic80k', repair_index_path, **kwargs):
        if experiment_arm not in ('base80k', 'full_semantic80k'):
            raise ValueError(experiment_arm)
        kwargs['llm_kwargs'] = dict(kwargs.get('llm_kwargs') or {}, full_action_mh=experiment_arm=='full_semantic80k')
        super().__init__(*args, experiment_arm='base', **kwargs)
        self.experiment_arm = experiment_arm
        self._repair_memory = VerifiedRecoveryMemory(repair_index_path)
        self._repair_instruction = ''
        self._repair_state_records = []

    async def _run_agent_loop(self, initial_prompt, chat, original_instruction=''):
        self._repair_instruction = original_instruction or initial_prompt
        return await super()._run_agent_loop(initial_prompt, chat, original_instruction)

    def _context_for_state(self, root_chat, root_prompt, turns):
        result = super()._context_for_state(root_chat, root_prompt, turns)
        feedback = turns[-1].terminal_output if turns else ''
        cases = self._repair_memory.retrieve(self._repair_instruction, feedback) if self.experiment_arm=='full_semantic80k' and not result[2] else []
        self._llm.repair_feedback = feedback
        self._llm.repair_cases = cases
        self._repair_state_records.append(dict(retained_turns=len(turns), confirmation=bool(result[2]),
            case_names=[c['task_name'] for c in cases], public_feedback_only=True))
        return result

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['full_action_semantic_round84'] = dict(arm=self.experiment_arm,
                scores=self._llm.semantic_score_records, response_scores=self._llm.full_action_score_records,
                state_records=self._repair_state_records, native_thought=True, reply_cap=self._llm.max_tokens,
                artificial_thought_cap=None, fixed_MH_prefix_cap=None, fixed_MH_event_cap=None,
                student_weights_frozen=True, online_external_teacher_calls=0,
                hidden_grade_used_online=False, all_generation_charged=self.returned_budget.used,
                bookkeeping_ceiling=self.returned_budget.limit, Fable_calls=0)

    def version(self):
        return '2026.10.13-round84-full-native-action-80k-'+self.experiment_arm
