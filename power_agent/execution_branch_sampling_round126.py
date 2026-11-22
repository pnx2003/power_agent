"""Sparse two-particle executed lookahead with public-probe resampling.

This is a finite-budget search heuristic. Its partial public rewards do not
define the full-task RL target, and it is not presented as exact ETS or SMC.
"""
import json
import math
from pathlib import Path
import shlex

from power_agent.artifact_mcmc_power import ArtifactMCMCPower
from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticTB21Agent
from power_agent.execution_resampling import resampling_probabilities, sequence_power_probabilities


class ExecutionBranchAgent(FullActionSemanticTB21Agent):
    def __init__(self, *args, experiment_arm='execution_branch', probe_task,
                 probe_program, branch_horizon=2, resample_beta=4., confidence_power_alpha=1.01, **kwargs):
        if experiment_arm not in ('execution_branch', 'execution_best2', 'public_feedback', 'confidence_power'):
            raise ValueError(experiment_arm)
        super().__init__(*args, experiment_arm='base80k', **kwargs)
        self.experiment_arm = experiment_arm
        self.probe_task = probe_task
        self.probe_program = Path(probe_program).read_text()
        self.branch_horizon = int(branch_horizon)
        self.resample_beta = float(resample_beta)
        self.confidence_power_alpha = float(confidence_power_alpha)
        self.branch_records = []
        self.probe_records = []

    async def _handle_llm_interaction(self, chat, prompt, original_instruction='', session=None):
        if self._publishing:
            # Public probe feedback is part of the sampled policy context.
            # Publish its exact recorded input, as the other feedback agents do.
            prompt = self._selected_state.turns[self._publish_index].input_prompt
        return await super()._handle_llm_interaction(chat, prompt, original_instruction, session)

    async def _save_checkpoint(self, branches, index, session, sample_id):
        # The base control normally omits filesystem commits. This search needs
        # actual restorable states, using the existing idle/busy checks.
        return await ArtifactMCMCPower._save_checkpoint(self, branches, index, session, sample_id)

    async def _probe(self, session, turns):
        command = 'cd /app && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 - ' + shlex.quote(self.probe_task)
        command += " <<'ROUND126_PROBE'\n" + self.probe_program + '\nROUND126_PROBE\n'
        response = await session.environment.exec(command, timeout_sec=180)
        prefix = 'ROUND126_PUBLIC_PROBE='
        lines = [l[len(prefix):] for l in (response.stdout or '').splitlines() if l.startswith(prefix)]
        result = json.loads(lines[-1]) if lines else dict(score=0., error='No completed probe result',
            stderr=(response.stderr or '')[-800:], return_code=response.return_code)
        result['valid_probe'] = bool(lines)
        record = dict(sample_ids=[t.sample_id for t in turns], **result)
        self.probe_records.append(record)
        self._event('executed_public_probe', **record)
        # Publish the real probe result as part of the retained public state.
        if turns:
            evidence = '\nIndependent public-input check:\n' + json.dumps(result, ensure_ascii=False)
            turns[-1].terminal_output += evidence
            turns[-1].observation += evidence
        return result

    async def _search_saved(self, branches, root_chat, root_prompt, hostname, session, responses):
        prefix = '/tmp/round126-original'
        copies = {'pytorch-model-recovery': ['weights.pt', 'dataset.pt'],
                  'portfolio-optimization': ['portfolio_baseline.py']}.get(self.probe_task, [])
        if copies:
            # Preserve public original inputs before the first model action.
            result = await session.environment.exec('mkdir -p ' + prefix + ' && cp ' +
                ' '.join('/app/' + n for n in copies) + ' ' + prefix + '/', timeout_sec=30)
            if result.return_code:
                raise RuntimeError('Could not preserve original public inputs: ' + result.stderr)
            root = await self._save_checkpoint(branches, 0, session, 0)
            self._retain([], [root], 0)
        elif self.probe_task == 'multi-source-data-merger':
            result = await session.environment.exec('mkdir -p ' + prefix +
                ' && cp -a /data ' + prefix + '/data', timeout_sec=30)
            if result.return_code:
                raise RuntimeError('Could not preserve original merge inputs: ' + result.stderr)
            root = await self._save_checkpoint(branches, 0, session, 0)
            self._retain([], [root], 0)
        turns, checkpoints, index = self._retained.turns, self._retained_checkpoints, self._retained_index
        events = 0
        while len(turns) < self._max_episodes:
            if turns and turns[-1].terminal:
                break
            self._require_sampling_budget('executed_branch_boundary')
            pending = bool(turns and turns[-1].pending_completion_after)
            eligible = (checkpoints[-1].image is not None and events < 2
                        and ((events == 0 and len(turns) >= 2) or pending))
            self._stage += 1
            if not eligible:
                turns, checkpoints = await self._extend_saved(turns, checkpoints, len(turns) + 1,
                    index, session, root_chat, root_prompt, self._seed(self._stage, 0), responses, True)
                continue
            events += 1
            cut_turns, cut_checkpoints = list(turns), list(checkpoints)
            horizon = min(self._max_episodes, len(turns) + self.branch_horizon)
            turns, checkpoints = await self._extend_saved(turns, checkpoints, horizon,
                index, session, root_chat, root_prompt, self._seed(self._stage, 0), responses, True)
            primary_probe = await self._probe(session, turns)
            self._retain(turns, checkpoints, index)
            if self.experiment_arm == 'public_feedback':
                self.branch_records.append(dict(branch_event_index=events, cut=len(cut_turns), particles=1,
                    scores=[primary_probe['score']], selected=0))
                continue
            other = 1 - index
            await self._environment._pause_branch_parent(branches.branch_containers[index])
            try:
                alternate_session = await self._fork_checkpoint(branches, other, cut_checkpoints[-1], hostname)
                alternative, alternative_checkpoints = await self._extend_saved(
                    cut_turns, cut_checkpoints, horizon, other, alternate_session,
                    root_chat, root_prompt, self._seed(self._stage, 1), responses, False)
                alternate_probe = await self._probe(alternate_session, alternative)
                scores = [primary_probe['score'], alternate_probe['score']]
                valid_probes = primary_probe['valid_probe'] and alternate_probe['valid_probe']
                probabilities = (resampling_probabilities(scores, self.resample_beta)
                                 if valid_probes else [1., 0.])
                confidence_scores = None
                if self.experiment_arm == 'confidence_power':
                    confidence_scores = [math.fsum(lp for t in suffix for lp in t.base_logprobs)
                        for suffix in [turns[len(cut_turns):], alternative[len(cut_turns):]]]
                    probabilities = sequence_power_probabilities(confidence_scores, self.confidence_power_alpha)
                    chosen = self._rng.choices([0, 1], weights=probabilities, k=1)[0]
                elif self.experiment_arm == 'execution_best2':
                    chosen = int(valid_probes and scores[1] > scores[0])
                    probabilities = [float(1 - chosen), float(chosen)]
                else:
                    chosen = self._rng.choices([0, 1], weights=probabilities, k=1)[0]
                record = dict(branch_event_index=events, cut=len(cut_turns), horizon=self.branch_horizon,
                    particles=2, primary_sample_ids=[t.sample_id for t in turns[len(cut_turns):]],
                    alternate_sample_ids=[t.sample_id for t in alternative[len(cut_turns):]],
                    scores=scores, probabilities=probabilities, selected=chosen,
                    valid_probes=valid_probes,
                    selector=('local_sequence_power' if confidence_scores is not None else
                              'argmax_primary_ties' if self.experiment_arm == 'execution_best2' else 'categorical_exp4'),
                    confidence_log_probabilities=confidence_scores,
                    confidence_power_alpha=self.confidence_power_alpha if confidence_scores is not None else None,
                    candidate_commands_executed_before_selection=True,
                    target=('Local full-reply sequence power preference; common public feedback, public scores not used for selection'
                            if confidence_scores is not None else
                            'Greedy public-probe choice over two executed continuations'
                            if self.experiment_arm == 'execution_best2' else
                            'Heuristic public-probe exponential preference over two executed continuations'))
                self.branch_records.append(record)
                self._event('executed_branch_selected', **record)
                if chosen:
                    turns, checkpoints, index, session = alternative, alternative_checkpoints, other, alternate_session
                    self._retain(turns, checkpoints, index)
                else:
                    await self._environment._pause_branch_parent(branches.branch_containers[other])
            finally:
                await self._environment._unpause_branch_parent(branches.branch_containers[index])
                self._incumbent_session = session
        self._retain(turns, checkpoints, index)

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['execution_branch_round126'] = dict(
                arm=self.experiment_arm, task=self.probe_task,
                branch_records=self.branch_records, probe_records=self.probe_records,
                max_branch_events=2, branch_horizon=self.branch_horizon,
                resample_beta=self.resample_beta, hidden_tests_used_online=False,
                confidence_power_alpha=self.confidence_power_alpha,
                exact_RL_distribution_claim=False, model='Qwen3.5-35B-A3B')

    def version(self):
        return '2026.10.15-round126-' + self.experiment_arm
