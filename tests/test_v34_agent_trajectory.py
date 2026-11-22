from scripts.run_tb21_v34_agent_trajectory_rerun import TASKS, build_config


def test_v34_reruns_all_v33_regressions_with_agent_adaptations():
    config = build_config()
    agent = config.agents[0]
    kwargs = agent.kwargs
    assert len(TASKS) == len(set(TASKS)) == 14
    assert config.n_concurrent_trials == agent.n_concurrent == 8
    assert agent.import_path.endswith(':AgentTrajectoryPowerReview')
    assert kwargs['temperature'] == kwargs['incumbent_temperature'] == 1.0
    assert kwargs['proposal_temperature'] == 0.25
    assert kwargs['trajectory_score_mode'] == 'turn_mean'
    assert kwargs['token_block_mode'] is False
    assert kwargs['block_num'] is None
    assert kwargs['proposal_timeout_sec'] == 300
    assert kwargs['proposal_budget_fraction'] == 0.35
    assert kwargs['final_candidate_selection'] is True
    assert kwargs['completion_repair_rounds'] == 0
