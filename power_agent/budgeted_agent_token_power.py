"""Agent adaptation: sparse token MH, loop recovery, and bounded public review.

The decision rule is a hybrid and does not produce exact sequence power samples.
All review evidence comes from the task and the retained agent's tool outputs.
"""

import time

from power_agent.factorial_artifact_mcmc_power import ExactTokenTrajectoryPowerMCMC
from power_agent.reviewed_artifact_mcmc_power import ReviewedArtifactMCMCPower


class BudgetedAgentTokenPower(ExactTokenTrajectoryPowerMCMC):
    def __init__(self, *args, public_completion_review=False, **kwargs):
        self._public_completion_review = bool(public_completion_review)
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'budgeted-agent-token-power'

    def version(self):
        return '2026.10.02.1'

    def _sampling_target(self):
        return 'bounded_agent_hybrid_not_exact_sequence_power_sampling'

    def _turn_from_response(self, response, prompt, seed):
        turn = super()._turn_from_response(response, prompt, seed)
        if (response.extra or {}).get('generation_status') != 'complete':
            turn.feedback += (
                ' Stop repeating the unfinished reasoning. Choose a different approach '
                'and use a small executable command to inspect or test the actual state. '
                'Move long constructions into a script instead of enumerating them in '
                'analysis. Do not declare completion until deliverables are checked.')
        return turn

    async def _search_saved(self, branches, root_chat, root_prompt, hostname, session, responses):
        self._search_root_prompt = root_prompt
        return await super()._search_saved(
            branches, root_chat, root_prompt, hostname, session, responses)

    async def _select_completed(self, root_chat, task, branches, hostname, responses):
        if not self._public_completion_review or not self._retained.turns:
            return await super()._select_completed(root_chat, task, branches, hostname, responses)
        started = time.monotonic()
        self._post_search_review = True
        self._repair_rounds_used = 0
        total_deadline = self._sampling_deadline + self._sampling_boundary_reserve_sec - 120
        self._sampling_deadline = min(total_deadline, started + self._completion_repair_budget_sec)
        previous = dict(candidate_id='incumbent', turns=list(self._retained.turns),
                        checkpoints=list(self._retained_checkpoints), index=self._retained_index)
        review = await self._assess(previous, root_chat._model, task, responses)
        selected = previous
        reason = 'Preserved incumbent after public task review.'
        # A missing/failed review alone is not permission to rewrite artifacts.
        grounded_issue = any(f.get('requirement_quote_verified') for f in review.get('findings', []))
        if (review['status'] == 'needs_work' and grounded_issue
                and self._completion_repair_rounds > 0
                and time.monotonic() + 30 < self._sampling_deadline):
            repaired = await ReviewedArtifactMCMCPower._repair(
                self, task, review, branches, hostname, root_chat, responses, 1)
            self._repair_rounds_used = 1
            repaired_review = await self._assess(repaired, root_chat._model, task, responses)
            if previous['checkpoints'][-1].image is None:
                selected, review = repaired, repaired_review
                reason = 'Continued the existing live process state.'
            else:
                selected, reason = await self._choose(
                    [previous, repaired], {'incumbent': review, repaired['candidate_id']: repaired_review},
                    root_chat._model, task, responses)
                await self._activate(selected, branches, hostname)
                review = repaired_review if selected['candidate_id'] == repaired['candidate_id'] else review
        self._last_review = review
        self._review_wall_seconds = time.monotonic() - started
        self._final_selection = dict(selected_candidate=selected['candidate_id'], reason=reason,
                                     review_status=review['status'])
        self._event('final_candidate_selected', **self._final_selection,
                    repair_rounds=self._repair_rounds_used, method='bounded_public_task_review',
                    hidden_verifier_used=False, wall_seconds=self._review_wall_seconds)

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(experiment_arm='v69_agent_adapted_token_power',
                           exact_sequence_power_target=False,
                           paper_target_preserved=False,
                           public_completion_review=self._public_completion_review,
                           review_enabled=self._public_completion_review,
                           final_output_method='bounded_agent_hybrid',
                           boundary_cut_probability=self._exact_boundary_cut_probability,
                           terminal_mh_disabled=self._exact_stop_search_on_terminal,
                           repetition_tail_tokens=self._exact_repetition_tail_tokens,
                           search_disabled_reason=self._search_disabled_reason,
                           hidden_verifier_used_online=False)
