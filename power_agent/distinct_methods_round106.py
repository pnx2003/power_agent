"""Three development methods: retrieval prompting, task best-of-two, delivery checks."""
from dataclasses import replace
import json
import math
import re

from harbor.models.metric import UsageInfo
from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM, FullActionSemanticTB21Agent
from power_agent.direct_action_reference_agent import OPEN_HEADER, CLOSED_HEADER
from power_agent.reference_context import normalized
from research.sampling.power_sampling import _Usage, render_qwen_chat

ARMS = ('experience_prompt', 'task_best2', 'delivery_check')
TASK_CRITIC = '''Evaluate a proposed NEXT ACTION against the complete task and current
public terminal evidence. Answer exactly YES or NO.
YES means this action is likely to make concrete progress toward satisfying the
task's actual requirements: implement a relevant correct solution, obtain a needed
diagnostic, or run a meaningful functional check. A completion declaration needs
visible evidence that the required artifacts and constraints have been satisfied.
NO means the action is unrelated, repeats unproductive work, hides a failure,
merely changes code without addressing its cause, or declares completion without
support. Consider data types, output paths, persistence, correctness and performance
requirements when applicable. A command exiting successfully is insufficient.
Judge only the supplied task, public evidence and complete proposed commands.
Do not assume access to hidden tests or invent the result of unexecuted commands.'''

DELIVERY_GUIDE = '''
Before declaring completion, verify the deliverables against the ORIGINAL TASK:
check the exact output paths, required formats and data types, persistence in a
fresh process, and any correctness or performance constraints. Run meaningful
public checks rather than printing a success message or checking syntax alone.
Save usable intermediate artifacts before a long computation, then update them
when it finishes. If a public check fails, repair the cause and rerun that check.
Only report completion after inspecting the results; a clean terminal is not proof.
'''


def task_cases(memory, instruction, feedback, limit=3):
    """Frozen positive examples, including states without a recognized error."""
    current = normalized(instruction)
    query = set(re.findall(r'[a-z][a-z0-9_+.-]{2,}', (instruction + ' ' + feedback[-6000:]).lower()))
    ranked = []
    for case in memory.cases:
        previous = normalized(case['instruction'])
        if previous == current or (len(previous) > 80 and previous in current):
            continue
        terms = set(re.findall(r'[a-z][a-z0-9_+.-]{2,}', (case['instruction'] + ' ' + case['before']).lower()))
        score = len(query & terms) / math.sqrt(max(1, len(terms)))
        if score:
            ranked.append((score, case))
    chosen, seen = [], set()
    for _, case in sorted(ranked, key=lambda item: item[0], reverse=True):
        if case['task_name'] not in seen:
            chosen.append(case)
            seen.add(case['task_name'])
        if len(chosen) == limit:
            break
    return chosen


def guidance(mode, memory, cases, pending=False):
    if mode == 'experience_prompt':
        return memory.guide(cases) + '\nAdapt only applicable procedures to the current task; verify their actual results.\n'
    if mode == 'delivery_check':
        return DELIVERY_GUIDE + ('\nThis is a completion confirmation: perform any missing public checks before confirming.\n' if pending else '')
    return ''


class DistinctMethodsLLM(FullActionSemanticLLM):
    def __init__(self, *args, distinct_method='experience_prompt', **kwargs):
        super().__init__(*args, **kwargs)
        self.distinct_method = distinct_method
        self.task_instruction = ''
        self.selection_records = []

    def classification_ids(self, cases, candidate):
        prompt = ('ORIGINAL TASK:\n' + self.task_instruction + '\nCURRENT PUBLIC TERMINAL:\n'
                  + self.repair_feedback[-6000:] + '\nPROPOSED ACTION:\n' + candidate + '\nAnswer YES or NO only.')
        rendered = render_qwen_chat([dict(role='system', content=TASK_CRITIC), dict(role='user', content=prompt)])
        assert rendered.endswith(OPEN_HEADER)
        return self.base_tokenizer.encode(rendered[:-len(OPEN_HEADER)] + CLOSED_HEADER, add_special_tokens=False).ids

    async def task_potential(self, response, usage):
        parsed = self._action_parser.parse_response(response.content)
        if response.extra['generation_status'] != 'complete' or parsed.error:
            return 0.
        candidate = json.dumps(dict(commands=[dict(keystrokes=c.keystrokes, duration=c.duration)
                                              for c in parsed.commands],
                                    task_complete=parsed.is_task_complete), ensure_ascii=False)
        tokens = self.base_tokenizer.encode(candidate, add_special_tokens=False).ids
        return await self._candidate_potential([], tokens, usage)

    async def continue_action_response(self, **kwargs):
        if (self.distinct_method != 'task_best2' or kwargs['prefix_token_ids']
                or self.completion_confirmation_mode):
            return await super().continue_action_response(**kwargs)
        self.action_calls += 1
        native = super(FullActionSemanticLLM, self).continue_action_response
        draw = dict(kwargs, max_new_tokens=min(kwargs['max_new_tokens'], self.max_tokens))
        primary = await native(**draw)
        proposed = await native(**dict(draw, seed=(kwargs['seed'] + 104729) % (2**31 - 1)))
        assert primary.prompt_token_ids == proposed.prompt_token_ids
        scores = _Usage()
        old_score = await self.task_potential(primary, scores)
        new_score = await self.task_potential(proposed, scores)
        choose_proposal = new_score > old_score
        selected = proposed if choose_proposal else primary
        record = dict(generation=self.action_calls, primary_B=old_score, proposal_B=new_score,
                      choose_proposal=choose_proposal, tie_policy='primary',
                      primary_ids=primary.completion_token_ids, proposal_ids=proposed.completion_token_ids,
                      primary_status=primary.extra['generation_status'], proposal_status=proposed.extra['generation_status'],
                      candidate_tools_executed=0, selector='argmax of two task-progress scores; not MH',
                      score_requests=scores.base_score_requests, score_input_tokens=scores.prompt_tokens)
        self.selection_records.append(record)
        usage = UsageInfo(prompt_tokens=scores.prompt_tokens + primary.usage.prompt_tokens + proposed.usage.prompt_tokens,
                          completion_tokens=scores.completion_tokens + primary.usage.completion_tokens + proposed.usage.completion_tokens,
                          cache_tokens=scores.cache_tokens + (primary.usage.cache_tokens or 0) + (proposed.usage.cache_tokens or 0),
                          cost_usd=0.)
        return replace(selected, usage=usage, extra=dict(selected.extra, task_best2=record))


class DistinctMethodsAgent(FullActionSemanticTB21Agent):
    LLM_CLASS = DistinctMethodsLLM

    def __init__(self, *args, experiment_arm='experience_prompt', **kwargs):
        if experiment_arm not in ARMS:
            raise ValueError(experiment_arm)
        kwargs['llm_kwargs'] = dict(kwargs.get('llm_kwargs') or {}, distinct_method=experiment_arm)
        super().__init__(*args, experiment_arm='base80k', **kwargs)
        self.experiment_arm = experiment_arm
        self.method_state_records = []

    def _context_for_state(self, root_chat, root_prompt, turns):
        chat, prompt, pending = super()._context_for_state(root_chat, root_prompt, turns)
        feedback = turns[-1].terminal_output if turns else ''
        self._llm.task_instruction = self._repair_instruction
        self._llm.repair_feedback = feedback
        cases = task_cases(self._repair_memory, self._repair_instruction, feedback) if self.experiment_arm == 'experience_prompt' else []
        extra = guidance(self.experiment_arm, self._repair_memory, cases, pending)
        self.method_state_records.append(dict(retained_turns=len(turns), pending_completion=bool(pending),
                                              retrieved_tasks=[c['task_name'] for c in cases], guidance_chars=len(extra)))
        return chat, prompt + extra, pending

    async def _handle_llm_interaction(self, chat, prompt, original_instruction='', session=None):
        if self._publishing:
            # Publish the exact prompt used by the sampled action, including
            # the retrieved examples or delivery reminder. No model call here.
            prompt = self._selected_state.turns[self._publish_index].input_prompt
        return await super()._handle_llm_interaction(chat, prompt, original_instruction, session)

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['distinct_methods_round106'] = dict(
                arm=self.experiment_arm, state_records=self.method_state_records,
                selection_records=self._llm.selection_records, scores=self._llm.semantic_score_records,
                all_generation_charged=self.returned_budget.used, hidden_tests_used_online=False,
                original_reply_cap=80000, exact_MH_claim=False)

    def version(self):
        return '2026.10.15-round106-' + self.experiment_arm
