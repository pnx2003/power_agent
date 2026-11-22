from scripts.defer_base_replications_round343 import defer_queued,amend


def test_missing_only_drain_preserves_valid_zero_and_running_attempts():
    valid=dict(task='zero',phase='terminal',valid=True,reward=0,attempts=[dict(valid=True,reward=0)])
    active=dict(task='active',phase='running',valid=False,attempts=[])
    missing=dict(task='missing',phase='queued',valid=False,attempts=[])
    duplicate=dict(task='duplicate',phase='queued',valid=False,attempts=[])
    manifest=dict(rows=[valid,active,missing,duplicate])
    assert defer_queued(manifest,{'missing'})==['duplicate']
    assert valid['valid'] and valid['reward']==0 and len(valid['attempts'])==1
    assert active['phase']=='running' and missing['phase']=='queued'
    assert duplicate['phase']=='deferred' and duplicate['attempts']==[]


def test_active_base_is_removed_without_skipping_next_dynamic_job():
    def job(name,policy):return dict(id=name,policy=policy)
    plan=dict(jobs=[job('base-done','fixed_base'),job('base-active','fixed_base'),
                    job('dynamic','method'),job('base-future','fixed_base'),job('control-done','fixed_explore')])
    result,deferred=amend(plan,'base-active',{'base-done','control-done'})
    assert [j['id'] for j in result['jobs']]==['base-done','control-done','dynamic']
    assert {j['id'] for j in deferred}=={'base-active','base-future'}
    # The already active frame consumed index 1; index 2 is now the method.
    assert result['jobs'][2]['id']=='dynamic'
    assert len(plan['jobs'])==5
