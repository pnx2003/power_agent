from power_agent.qwen_two_node_round411 import endpoints, job_routes


def test_retired_routes_merge_into_one_capacity_pool():
    assert endpoints(['http://109.22.128.147:18600',
                      'http://109.22.128.168:18600',
                      'http://127.0.0.1:18600']) == ['http://127.0.0.1:18600']


def test_routing_preserves_experiment_and_glm_configuration():
    job = {'endpoint': 'http://109.22.128.147:18600',
           'endpoints': ['http://109.22.128.168:18600'],
           'policy': 'sentry_author', 'seed': 111, 'tasks': ['a', 'b'],
           'calibration_path': '/frozen/monitor.pkl'}
    routed = job_routes(job)
    assert routed == dict(job, endpoint='http://127.0.0.1:18600',
                         endpoints=['http://127.0.0.1:18600'])
    assert job['endpoint'] == 'http://109.22.128.147:18600'
    assert endpoints(['http://109.22.128.145:8000']) == ['http://109.22.128.145:8000']


def test_worker_retries_infrastructure_without_touching_valid_zero_or_active_tasks():
    from power_agent.skills_worker_retry_round411 import reopen_worker_failures
    rows = [
        dict(worker='w0', phase='terminal', valid=False, attempts=[{}]*3),
        dict(worker='w0', phase='terminal', valid=True, reward=0),
        dict(worker='w0', phase='running', valid=False),
        dict(worker='w1', phase='terminal', valid=False),
        dict(worker='w0', phase='resource_blocked', valid=False),
    ]
    assert reopen_worker_failures(rows, 'w0') == 1
    assert rows[0]['phase'] == 'queued' and rows[0]['attempt_limit'] == 5
    assert rows[1] == dict(worker='w0', phase='terminal', valid=True, reward=0)
    assert [r['phase'] for r in rows[2:]] == ['running', 'terminal', 'resource_blocked']
