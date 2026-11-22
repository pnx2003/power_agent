import asyncio
import time
from types import SimpleNamespace

import pytest
from harbor.llms.chat import Chat

from power_agent.artifact_mcmc_power import ArtifactCheckpoint, ArtifactMCMCPower
from power_agent.factorial_artifact_mcmc_power import (
    AgentTrajectoryPowerReview,
    ExactPolicyState,
    ExactTokenTrajectoryPowerMCMC,
    ExactTrajectoryPowerMCMC,
    PartialPolicyTurn,
    SingleTrajectory,
    SingleTrajectoryReview,
    TrajectoryMCMC,
    TrajectoryMCMCReview,
)
from power_agent.incremental_mcmc_power_smc import IncompleteGenerationError
from power_agent.reviewed_artifact_mcmc_power import ReviewedArtifactMCMCPower
from tests.test_cumulative_mcmc_power import turn
from tests.test_v28_review import make_reviewed

CELLS = [SingleTrajectory, SingleTrajectoryReview, TrajectoryMCMC, TrajectoryMCMCReview]


@pytest.mark.parametrize('cls', CELLS)
def test_cell_constructor_explicitly_disables_search_and_archiving(cls, monkeypatch):
    def parent(self, *args, **kwargs):
        self._mcmc_steps = kwargs['mcmc_steps']
        self._final_candidate_selection = kwargs['final_candidate_selection']
    monkeypatch.setattr(ReviewedArtifactMCMCPower, '__init__', parent)
    agent = cls(mcmc_steps=4, final_candidate_selection=not cls.REVIEW_ENABLED)
    assert agent._mcmc_steps == (4 if cls.SEARCH_ENABLED else 0)
    assert agent._final_candidate_selection is cls.REVIEW_ENABLED
    assert agent._configured_mcmc_steps == 4


@pytest.mark.parametrize(
    'field,value,message',
    [
        ('token_block_mode', True, 'token_block_mode'),
        ('trajectory_score_mode', 'turn_mean', 'trajectory_score_mode'),
        ('length_normalize_scores', True, 'length_normalize_scores'),
        ('repetition_penalty', 0.5, 'repetition_penalty'),
        ('recent_cut_probability', 0.5, 'recent_cut_probability'),
        ('proposal_temperature', 1.0, 'proposal_temperature'),
    ],
)
def test_exact_trajectory_power_guards_paper_target(monkeypatch, field, value, message):
    def parent(self, *args, **kwargs):
        for name in ('mcmc_steps', 'fixed_alpha', 'proposal_temperature',
                     'token_block_mode', 'trajectory_score_mode',
                     'length_normalize_scores', 'repetition_penalty',
                     'recent_cut_probability'):
            setattr(self, '_' + name, kwargs[name])
        self._final_candidate_selection = kwargs['final_candidate_selection']

    monkeypatch.setattr(ReviewedArtifactMCMCPower, '__init__', parent)
    kwargs = dict(
        mcmc_steps=10, fixed_alpha=4, proposal_temperature=0.25,
        token_block_mode=False, trajectory_score_mode='token_sum',
        length_normalize_scores=False, repetition_penalty=0,
        recent_cut_probability=0, final_candidate_selection=True,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=message):
        ExactTrajectoryPowerMCMC(**kwargs)


def test_exact_trajectory_power_accepts_paper_kernel(monkeypatch):
    def parent(self, *args, **kwargs):
        for name in ('mcmc_steps', 'fixed_alpha', 'proposal_temperature',
                     'token_block_mode', 'trajectory_score_mode',
                     'length_normalize_scores', 'repetition_penalty',
                     'recent_cut_probability'):
            setattr(self, '_' + name, kwargs[name])
        self._final_candidate_selection = kwargs['final_candidate_selection']

    monkeypatch.setattr(ReviewedArtifactMCMCPower, '__init__', parent)
    agent = ExactTrajectoryPowerMCMC(
        mcmc_steps=10, fixed_alpha=4, proposal_temperature=0.25,
        token_block_mode=False, trajectory_score_mode='token_sum',
        length_normalize_scores=False, repetition_penalty=0,
        recent_cut_probability=0, final_candidate_selection=True,
    )
    assert not agent._final_candidate_selection
    assert agent._sampling_target() == (
        'paper_sequence_power_target_on_agent_actions_'
        'with_uniform_restorable_turn_boundaries')


@pytest.mark.parametrize(
    'field,value,message',
    [
        ('token_block_mode', False, 'token_block_mode'),
        ('trajectory_score_mode', 'turn_mean', 'trajectory_score_mode'),
        ('length_normalize_scores', True, 'length_normalize_scores'),
        ('repetition_penalty', 0.5, 'repetition_penalty'),
        ('recent_cut_probability', 0.5, 'recent_cut_probability'),
        ('cut_distribution_mode', 'boundary_mixture', 'cut_distribution_mode'),
        ('proposal_temperature', 1.0, 'proposal_temperature'),
        ('incumbent_temperature', 1.0, 'incumbent_temperature'),
    ],
)
def test_exact_token_trajectory_guards_kernel(monkeypatch, field, value, message):
    def parent(self, *args, **kwargs):
        for name in ('mcmc_steps', 'fixed_alpha', 'proposal_temperature',
                     'incumbent_temperature', 'token_block_mode', 'trajectory_score_mode',
                     'length_normalize_scores', 'repetition_penalty',
                     'recent_cut_probability', 'cut_distribution_mode',
                     'require_restorable_turns', 'defer_mcmc_while_busy'):
            setattr(self, '_' + name, kwargs[name])
        self._final_candidate_selection = kwargs['final_candidate_selection']

    monkeypatch.setattr(ReviewedArtifactMCMCPower, '__init__', parent)
    kwargs = dict(
        mcmc_steps=2, fixed_alpha=2, proposal_temperature=0.5,
        incumbent_temperature=0.5, token_block_mode=True,
        trajectory_score_mode='token_sum', length_normalize_scores=False,
        repetition_penalty=0, recent_cut_probability=0,
        cut_distribution_mode='exact_policy_token', final_candidate_selection=False,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=message):
        ExactTokenTrajectoryPowerMCMC(**kwargs)


def test_exact_token_trajectory_accepts_shared_low_temperature_kernel(monkeypatch):
    def parent(self, *args, **kwargs):
        for name in ('mcmc_steps', 'fixed_alpha', 'proposal_temperature',
                     'incumbent_temperature', 'token_block_mode', 'trajectory_score_mode',
                     'length_normalize_scores', 'repetition_penalty',
                     'recent_cut_probability', 'cut_distribution_mode',
                     'require_restorable_turns', 'defer_mcmc_while_busy'):
            setattr(self, '_' + name, kwargs[name])
        self._final_candidate_selection = kwargs['final_candidate_selection']

    monkeypatch.setattr(ReviewedArtifactMCMCPower, '__init__', parent)
    agent = ExactTokenTrajectoryPowerMCMC(
        mcmc_steps=2, fixed_alpha=2, proposal_temperature=0.5,
        incumbent_temperature=0.5, token_block_mode=True,
        trajectory_score_mode='token_sum', length_normalize_scores=False,
        repetition_penalty=0, recent_cut_probability=0,
        cut_distribution_mode='exact_policy_token', final_candidate_selection=True,
        defer_mcmc_while_busy=True,
    )
    assert agent._final_candidate_selection is False
    assert agent._require_restorable_turns is False
    assert agent._defer_mcmc_while_busy is True
    assert agent._max_proposal_failures_per_stage == 2
    assert agent._mcmc_step_accounting == 'proposal_draws_including_invalid_self_transitions'
    assert agent._incumbent_generation_attempts == 1
    assert agent._propagate_sampling_errors is True
    assert agent._sampling_target() == (
        'paper_sequence_power_target_on_agent_policy_tokens_'
        'with_uniform_restorable_policy_token_cuts')


def test_exact_token_trajectory_disables_post_mh_terminal_selector(monkeypatch):
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    events = []

    async def select(self, root_chat, task, branches, hostname, responses):
        raise AssertionError('paper-exact mode must not call the post-MH selector')

    monkeypatch.setattr(ArtifactMCMCPower, '_select_completed', select)
    agent._event = lambda event, **fields: events.append((event, fields))
    args = (object(), 'task', object(), 'host', [])
    asyncio.run(agent._select_completed(*args))
    assert events == [('post_mh_selection_disabled', {
        'selected_candidate': 'incumbent',
        'reason': 'paper_exact_returns_retained_mh_state',
    })]


def test_exact_token_cut_preserves_turn_local_prefix_and_pre_action_snapshot():
    first, second = turn(1), turn(2)
    first.response.completion_token_ids = [10, 11, 12]
    first.base_logprobs = [-1.0, -1.1, -1.2]
    first.proposal_logprobs = [-0.5, -0.6, -0.7]
    second.response.completion_token_ids = [20, 21]
    second.base_logprobs = [-2.0, -2.1]
    second.proposal_logprobs = [-0.8, -0.9]
    checkpoints = [
        ArtifactCheckpoint('root', '/', 0),
        ArtifactCheckpoint('after-first', '/', 1),
        ArtifactCheckpoint('after-second', '/', 2),
    ]
    state = ExactPolicyState(
        [first, second], checkpoints,
        PartialPolicyTurn('prompt-3', [30, 31], [-3.0, -3.1], [-1.0, -1.1], 7),
    )

    inside_first = ExactTokenTrajectoryPowerMCMC._prefix_at_token_cut(state, 2)
    assert inside_first.turns == []
    assert [item.image for item in inside_first.checkpoints] == ['root']
    assert inside_first.partial.token_ids == [10, 11]
    assert inside_first.partial.base_logprobs == [-1.0, -1.1]

    at_second_start = ExactTokenTrajectoryPowerMCMC._prefix_at_token_cut(state, 3)
    assert at_second_start.turns == [first]
    assert [item.image for item in at_second_start.checkpoints] == ['root', 'after-first']
    assert at_second_start.partial.token_ids == []
    assert at_second_start.partial.input_prompt == second.input_prompt

    inside_existing_partial = ExactTokenTrajectoryPowerMCMC._prefix_at_token_cut(state, 6)
    assert inside_existing_partial.turns == [first, second]
    assert inside_existing_partial.partial.token_ids == [30]


def test_exact_token_cut_space_excludes_turns_without_pre_action_snapshot():
    first, busy, after_busy = turn(1), turn(2), turn(3)
    first.response.completion_token_ids = [10, 11]
    busy.response.completion_token_ids = [20, 21, 22]
    after_busy.response.completion_token_ids = [30]
    state = ExactPolicyState(
        [first, busy, after_busy],
        [
            ArtifactCheckpoint('root', '/', 0),
            ArtifactCheckpoint('after-first', '/', 1),
            ArtifactCheckpoint(None, '/', 2),
            ArtifactCheckpoint('after-busy', '/', 3),
        ],
        PartialPolicyTurn('prompt-4', [40, 41], [-1, -1], [-1, -1], 9),
    )

    assert ExactTokenTrajectoryPowerMCMC._restorable_token_cuts(state) == [0, 1, 2, 3, 4, 6, 7]


def test_exact_token_capped_incumbent_redraws_from_latest_completed_prefix():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    root = ArtifactCheckpoint('root', '/', 0)
    completed = turn(1)
    checkpoint = ArtifactCheckpoint('after-completed', '/', 1)
    retained = ExactPolicyState([completed], [root, checkpoint])
    initial = ExactPolicyState(
        [completed], [root, checkpoint],
        PartialPolicyTurn('next', [7, 8], [-1, -1], [-1, -1], 1),
    )
    agent._incumbent_generation_attempts = 3
    agent._stage = 4
    agent._retained = SimpleNamespace(turns=[completed])
    agent._retained_checkpoints = [root, checkpoint]
    agent._retained_index = 0
    agent._seed = lambda stage, iteration: stage * 100 + iteration
    events = []
    agent._event = lambda event, **values: events.append(dict(event=event, **values))
    calls = []

    async def extend(state, target, index, session, root_chat, root_prompt,
                     seed, responses, retain):
        calls.append((state, seed, retain))
        if len(calls) < 3:
            raise IncompleteGenerationError(
                'Per-turn token limit reached before an executable action')
        return retained

    agent._extend_exact_state = extend
    chat = SimpleNamespace(_model=SimpleNamespace(max_tokens=131_072))
    result = asyncio.run(agent._extend_incumbent_exact_state(
        initial, 12, 0, object(), chat, 'root', []))

    assert result is retained
    assert calls[0][0].partial is initial.partial
    assert calls[1][0].partial is None and calls[2][0].partial is None
    assert [seed for _, seed, _ in calls] == [400, 399, 398]
    assert all(retain for _, _, retain in calls)
    assert len(events) == 2
    assert events[0]['discarded_partial_turn_tokens'] == 131_072


@pytest.mark.parametrize('failure_type', [IncompleteGenerationError, RuntimeError])
def test_exact_token_stage_counts_invalid_draws_and_aborts_infra(monkeypatch, failure_type):
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    base = turn(1)
    base.response.completion_token_ids = [10, 11]
    base.base_logprobs = [-1.0, -1.0]
    base.proposal_logprobs = [-0.5, -0.5]
    checkpoints = [
        ArtifactCheckpoint('root', '/', 0),
        ArtifactCheckpoint('base', '/', 1),
    ]
    state = ExactPolicyState([base], checkpoints)
    agent._retained = SimpleNamespace(turns=[base])
    agent._retained_checkpoints = checkpoints
    agent._retained_index = 0
    agent._block_num = 1
    agent._stage = 0
    agent._block_size = 2
    agent._mcmc_steps = 4
    agent._fixed_alpha = 2
    agent._sampling_budget_sec = 60
    agent._sampling_deadline = time.monotonic() + 60
    agent._proposal_timeout_sec = 10
    agent._proposal_budget_fraction = None
    agent._proposal_spent_sec = 0
    agent._diagnostics = []
    agent._rng = SimpleNamespace(randrange=lambda _: 0, random=lambda: 0.5)
    events = []
    seeds = []
    proposal_calls = 0

    async def extend(current, target_tokens, index, session, root_chat, root_prompt,
                     seed, responses, retain):
        nonlocal proposal_calls
        seeds.append(seed)
        if retain:
            return state
        proposal_calls += 1
        if proposal_calls == 1:
            raise failure_type('proposal failure')
        candidate = turn(10 + proposal_calls)
        candidate.response.completion_token_ids = [20, 21]
        candidate.base_logprobs = [-1.0, -1.0]
        candidate.proposal_logprobs = [-0.5, -0.5]
        return ExactPolicyState(
            [candidate],
            [ArtifactCheckpoint('root', '/', 0),
             ArtifactCheckpoint(f'candidate-{proposal_calls}', '/', candidate.sample_id)],
        )

    async def noop(*args, **kwargs):
        return None

    async def fork(*args, **kwargs):
        return object()

    agent._extend_exact_state = extend
    agent._fork_checkpoint = fork
    agent._collect_checkpoints = noop
    agent._retain = lambda *args: None
    agent._event = lambda event, **values: events.append(dict(event=event, **values))
    agent._seed = lambda stage, iteration: iteration
    agent._environment = SimpleNamespace(
        _pause_branch_parent=noop,
        _unpause_branch_parent=noop,
    )
    branches = SimpleNamespace(branch_containers=('left', 'right'))

    expected = IncompleteGenerationError if failure_type is IncompleteGenerationError else RuntimeError
    message = 'token budget ended' if failure_type is IncompleteGenerationError else 'proposal failure'
    with pytest.raises(expected, match=message):
        asyncio.run(agent._search_saved(
            branches, object(), 'root', 'host', object(), []))

    if failure_type is RuntimeError:
        assert proposal_calls == 1
        assert any(e['event'] == 'exact_token_proposal_aborted' for e in events)
        return

    proposals = [event for event in events if event['event'] == 'exact_token_proposal']
    failures = [event for event in events if event['event'] == 'exact_token_proposal_failed']
    stage = next(event for event in events if event['event'] == 'exact_token_stage_selected')
    assert proposal_calls == stage['mh_attempts'] == stage['configured_mcmc_steps'] == 4
    assert len(proposals) == stage['scored_proposals'] == 3
    assert stage['mcmc_complete'] is True
    assert len(failures) == stage['proposal_failures'] == 1
    assert seeds == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    ('live', 'defer_while_busy', 'expected_proposals'),
    [(False, False, 4), (True, False, 4), (True, True, 0)],
)
def test_exact_token_terminal_block_completes_declared_mh_steps(
        live, defer_while_busy, expected_proposals):
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    initial = turn(1)
    initial.response.completion_token_ids = [10]
    initial.base_logprobs = [-1.0]
    initial.proposal_logprobs = [-0.5]
    terminal = turn(2, complete=True)
    terminal.terminal = True
    terminal.response.completion_token_ids = [20, 21]
    terminal.base_logprobs = [-1.0, -1.0]
    terminal.proposal_logprobs = [-0.5, -0.5]
    root = ArtifactCheckpoint('root', '/', 0)
    initial_checkpoint = ArtifactCheckpoint('initial', '/', 1)
    terminal_checkpoint = ArtifactCheckpoint(None if live else 'terminal', '/', 2)
    terminal_state = ExactPolicyState(
        [terminal], [root, terminal_checkpoint]
    )
    agent._retained = SimpleNamespace(turns=[initial])
    agent._retained_checkpoints = [root, initial_checkpoint]
    agent._retained_index = 0
    agent._block_num = 1
    agent._stage = 0
    agent._block_size = 2
    agent._mcmc_steps = 4
    agent._defer_mcmc_while_busy = defer_while_busy
    agent._fixed_alpha = 2
    agent._sampling_budget_sec = 60
    agent._sampling_deadline = time.monotonic() + 60
    agent._proposal_timeout_sec = 10
    agent._proposal_budget_fraction = None
    agent._proposal_spent_sec = 0
    agent._diagnostics = []
    agent._rng = SimpleNamespace(randrange=lambda _: 0, random=lambda: 0.5)
    events = []
    proposal_calls = 0

    async def extend(current, target_tokens, index, session, root_chat, root_prompt,
                     seed, responses, retain):
        nonlocal proposal_calls
        if retain:
            return terminal_state
        proposal_calls += 1
        candidate = turn(10 + proposal_calls, complete=True)
        candidate.terminal = True
        candidate.response.completion_token_ids = [30, 31]
        candidate.base_logprobs = [-1.0, -1.0]
        candidate.proposal_logprobs = [-0.5, -0.5]
        return ExactPolicyState(
            [candidate],
            [root, ArtifactCheckpoint(
                None if live else f'candidate-{proposal_calls}', '/', candidate.sample_id)],
        )

    async def noop(*args, **kwargs):
        return None

    async def fork(*args, **kwargs):
        return object()

    agent._extend_exact_state = extend
    agent._fork_checkpoint = fork
    agent._collect_checkpoints = noop
    agent._retain = lambda *args: None
    agent._event = lambda event, **values: events.append(dict(event=event, **values))
    agent._seed = lambda stage, iteration: iteration
    agent._environment = SimpleNamespace(
        _pause_branch_parent=noop,
        _unpause_branch_parent=noop,
    )
    branches = SimpleNamespace(branch_containers=('left', 'right'))

    asyncio.run(agent._search_saved(
        branches, object(), 'root', 'host', object(), []))

    proposals = [event for event in events if event['event'] == 'exact_token_proposal']
    stage = next(event for event in events if event['event'] == 'exact_token_stage_selected')
    assert proposal_calls == len(proposals) == stage['mh_attempts'] == expected_proposals
    assert stage['terminal'] is True
    assert stage['configured_mcmc_steps'] == 4
    assert stage['mcmc_complete'] is (expected_proposals == 4)
    deferred = [event for event in events
                if event['event'] == 'exact_token_mcmc_deferred']
    assert bool(deferred) is (expected_proposals == 0)


def test_agent_trajectory_power_review_uses_length_stable_reviewed_kernel(monkeypatch):
    def parent(self, *args, **kwargs):
        for name in ('mcmc_steps', 'fixed_alpha', 'proposal_temperature',
                     'incumbent_temperature', 'token_block_mode',
                     'trajectory_score_mode', 'length_normalize_scores'):
            setattr(self, '_' + name, kwargs[name])
        self._final_candidate_selection = kwargs['final_candidate_selection']

    monkeypatch.setattr(ReviewedArtifactMCMCPower, '__init__', parent)
    agent = AgentTrajectoryPowerReview(
        mcmc_steps=10, fixed_alpha=4, proposal_temperature=0.25,
        incumbent_temperature=1.0, token_block_mode=False,
        trajectory_score_mode='turn_mean', length_normalize_scores=False,
        final_candidate_selection=False,
    )
    assert agent._final_candidate_selection
    assert agent._incumbent_temperature == 1.0
    assert agent._proposal_temperature == 0.25


@pytest.mark.parametrize('cls', CELLS)
def test_four_cells_execute_the_declared_search_and_review_stages(cls, tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_reviewed(tmp_path, monkeypatch)
    agent.__class__ = cls
    agent._mcmc_steps = 1 if cls.SEARCH_ENABLED else 0
    agent._configured_mcmc_steps = 1
    agent._final_candidate_selection = cls.REVIEW_ENABLED
    review_calls = []

    async def assess(option, *args):
        review_calls.append(option['candidate_id'])
        return dict(status='complete', findings=[], numeric_checks=[], reason='verified')

    async def choose(options, *args):
        return options[0], 'Retain incumbent for this integration fixture.'

    agent._assess, agent._choose = assess, choose
    state = asyncio.run(agent._sample_cumulative('root', Chat(SimpleNamespace(model_name='test'))))
    assert bool([e for e in events if e['event']=='proposal']) is cls.SEARCH_ENABLED
    assert bool(review_calls) is cls.REVIEW_ENABLED
    assert bool([e for e in events if e['event']=='completed_candidate_saved']) is cls.REVIEW_ENABLED
    assert env.selected == [t.sample_id for t in state.turns]
    if not cls.SEARCH_ENABLED:
        assert executed == [1, 2] and loaded == []
    if not cls.REVIEW_ENABLED:
        assert agent._repair_rounds_used == 0 and agent._review_calls == 0
        assert agent._final_selection['selected_candidate'] == 'incumbent'


def test_real_harbor_loop_publishes_142_turns_without_remote_io(tmp_path, monkeypatch):
    agent, _, _, _, events = make_reviewed(tmp_path, monkeypatch)
    turns = [turn(i, complete=i in (1, 2, 141, 142)) for i in range(1, 143)]
    turns[1].terminal = turns[-1].terminal = True
    turns[2].input_prompt += '\nIndependent review: repair the earlier result.'

    async def selected(*args):
        agent._repair_rounds_used = 1
        return SimpleNamespace(turns=turns)

    class UnavailableRemoteSession:
        async def is_session_alive(self):
            raise AssertionError('Publishing saved records contacted the remote terminal')

    remote = UnavailableRemoteSession()
    agent._sample_cumulative = selected
    for key, value in dict(_session=remote, _context=SimpleNamespace(),
            _enable_summarize=False, _pending_subagent_refs=None, _pending_handoff_prompt=None,
            _save_raw_content_in_trajectory=False, _pending_completion=False,
            _trajectory_steps=[], _model_name='test').items():
        setattr(agent, key, value)
    agent._dump_trajectory = lambda: None
    agent._limit_output_length = lambda output: output
    agent._get_completion_confirmation_message = lambda output: output+'\nConfirm completion'
    chat = Chat(SimpleNamespace(model_name='test'))
    asyncio.run(agent._run_agent_loop('root', chat, 'task'))
    assert agent._session is remote
    assert agent._publish_index == len(agent._trajectory_steps) == 142
    assert agent._retained_state_published
    assert agent._trajectory_steps[-1].observation.results[0].content == 'output-142'
    assert any('Independent review' in str(m) for m in chat.messages)
    assert next(e for e in events if e['event']=='publication_completed')['remote_calls'] == 0
