from power_agent.clawarena_scenario_round466 import scenario_ids, identify_scenario


def test_current_audio_job_overrides_old_non_audio_inventory():
    inventory=[dict(scenario_id='s_board_governance_pack',status='queued')]
    job=dict(benchmark='clawarena',tasks=['s_ab_test_postmortem','s_smart_home_anomaly_triage'])
    allowed=scenario_ids(inventory,job)
    message=[dict(role='user',content='Question\n<system-reminder>Environment\n'
        '  scenario_id: s_smart_home_anomaly_triage\n</system-reminder>')]
    assert identify_scenario(message,allowed)=='s_smart_home_anomaly_triage'


def test_separate_audio_scenarios_have_distinct_request_counter_keys():
    allowed=['s_ab_test_postmortem','s_smart_home_anomaly_triage']
    counters={}
    ordinals=[]
    for scenario in [allowed[0],allowed[1],allowed[0]]:
        name=identify_scenario([dict(role='user',content='Environment\nscenario_id: '+scenario)],allowed)
        key=(name,'main')
        counters[key]=counters.get(key,0)+1
        ordinals.append(counters[key])
    assert ordinals==[1,1,2]
