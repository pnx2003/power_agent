from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal


def test_new_pane_error_is_seen_when_incremental_contains_only_prompt():
    signal = ScreenFeedbackSignal()
    signal.update('Current Terminal Screen:\nroot@vm:/app#\n\nNew Terminal Output:\nroot@vm:/app#\n')
    params, active, _ = signal.update(
        'Current Terminal Screen:\nroot@vm:/app# python run.py\n'
        'pytesseract.pytesseract.TesseractNotFoundError: tesseract is not installed\n'
        'root@vm:/app#\n\nNew Terminal Output:\nroot@vm:/app#\n')
    assert active and params == dict(temperature=1., presence_penalty=1.5)


def test_old_error_remaining_on_screen_does_not_retrigger_after_success():
    signal = ScreenFeedbackSignal()
    old = 'root@vm:/app# python bad.py\nValueError: bad\nroot@vm:/app#'
    signal.update('Current Terminal Screen:\n'+old+'\n\nNew Terminal Output:\n')
    _, active, delta = signal.update('Current Terminal Screen:\n'+old+' python good.py\nsuccess\nroot@vm:/app#\n\nNew Terminal Output:\n')
    assert not active and 'ValueError' not in delta


def test_error_seen_incrementally_is_not_recounted_in_the_next_pane():
    signal = ScreenFeedbackSignal()
    signal.update('Current Terminal Screen:\nroot@vm:/app#\n\nNew Terminal Output:\n')
    _, active, _ = signal.update('New Terminal Output:\nValueError: bad\nroot@vm:/app#\n')
    assert active
    _, active, delta = signal.update('Current Terminal Screen:\nroot@vm:/app#\nValueError: bad\nroot@vm:/app#\n\nNew Terminal Output:\n')
    assert not active and 'ValueError' not in delta


def test_recovery_survives_real_generation_context_rebuild(monkeypatch):
    """Exercise the context hook used before every exact-token generation."""
    import asyncio
    from types import SimpleNamespace
    from harbor.llms.base import LLMResponse
    from harbor.llms.chat import Chat
    from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
    from power_agent.screen_feedback_recipe_round167 import ScreenFeedbackRecipeAgent

    agent = object.__new__(ScreenFeedbackRecipeAgent)
    agent._llm = SimpleNamespace()
    agent.experiment_arm = 'base80k'
    agent._post_search_review = False
    agent.diagnostic_arm = 'base'
    agent._repair_state_records = []
    agent.screen_feedback_signal = ScreenFeedbackSignal()
    agent.screen_feedback_modes = []
    agent._event = lambda *args, **kwargs: None
    observations = iter([
        'Previous response had parsing errors:\nERROR: No commands were executed.',
        'Current Terminal Screen:\nValueError: tool failure\nNew Terminal Output:\n',
        'Current Terminal Screen:\nValueError: tool failure\nsuccess\nNew Terminal Output:\n',
    ])

    async def transition(self, turn, session, pending_completion, **kwargs):
        turn.observation = next(observations)
        return turn.observation, False, False

    monkeypatch.setattr(CodeRecipeAgent, '_advance_turn_in_branch', transition)

    async def replay():
        root = Chat(agent._llm)
        turns = []
        for sample_id, expected in enumerate([1., 1., .6], 1):
            turn = SimpleNamespace(sample_id=sample_id, terminal_output='',
                response=LLMResponse(content='{}'), pending_completion_after=False)
            await agent._advance_turn_in_branch(turn, None, False)
            turns.append(turn)
            chat, prompt, _ = agent._context_for_state(root, 'task', turns)
            assert prompt == turn.observation and chat._model is agent._llm
            assert agent._llm.recipe_parameters['temperature'] == expected
            assert agent._proposal_temperature == agent._incumbent_temperature == expected
            assert agent._llm.proposal_temperature == expected

    asyncio.run(replay())
