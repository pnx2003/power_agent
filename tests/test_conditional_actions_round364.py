import json
from unittest.mock import patch

from scripts.probe_conditional_actions_round364 import assess, public_observation
from scripts import shared_endpoint_actor_reservations as registry


def test_command_assessment_parses_without_executing_substitutions(tmp_path):
    marker=tmp_path/'must-not-exist'
    response=json.dumps(dict(analysis='Inspect.',plan='Inspect.',
        commands=[dict(keystrokes=f'echo $(touch {marker})\n',duration=1)],task_complete=False))
    result=assess(response)
    assert result['parser_accepted'] and result['shell_syntax_valid']
    assert not marker.exists()


def test_action_schema_and_shell_syntax_are_separate_proxies():
    result=assess(json.dumps(dict(analysis='Inspect.',plan='Inspect.',
        commands=[dict(keystrokes='if then\n',duration=1)])))
    assert result['parser_accepted'] and result['shell_syntax_valid'] is False
    assert assess('No JSON was produced.')['parser_accepted'] is False


def test_public_screen_is_kept_for_new_line_difference_detection():
    text='<|im_start|>user\nCurrent Terminal Screen:\nmain.c:3:4: error: expected ;\nNew Terminal Output:\n(no new output)<|im_end|>\n<|im_start|>assistant\n<think>\n'
    result=public_observation(text)
    assert result.startswith('Current Terminal Screen:') and 'main.c:3:4:' in result
    assert public_observation('<|im_start|>user\nTask instructions.<|im_end|>') is None


def test_idle_only_diagnostics_cannot_take_capacity_while_a_benchmark_is_active(tmp_path):
    with patch.object(registry,'REGISTRY',tmp_path/'registry.json'),patch.object(registry,'LOCK',tmp_path/'registry.lock'):
        actor=registry.acquire('http://model:18600',1,'actual-trial','tb21-native-request348')
        assert registry.acquire('http://model:18600',1,'diagnostic','conditional-action364',require_idle=True) is None
        registry.release(actor['token'])
        diagnostic=registry.acquire('http://model:18600',1,'diagnostic','conditional-action364',require_idle=True)
        assert diagnostic is not None
        # Official evaluation keeps priority and can use the remaining slots.
        actor=registry.acquire('http://model:18600',7,'actual-trial','tb21-native-request348')
        assert actor is not None
        assert registry.acquire('http://model:18600',1,'overflow','tb21-native-request348') is None


def test_compaction_preserves_active_claims_and_complete_release_history(tmp_path):
    path=tmp_path/'registry.json'
    released=[dict(token=f'old{i}',kind='tb21-native-request348',released_at=f'{i:05}') for i in range(600)]
    special=dict(token='paired-yield',kind='paired-guide-collection',released_at='00001')
    path.write_text(json.dumps(dict(reservations=[],released=released+[special])))
    with patch.object(registry,'REGISTRY',path),patch.object(registry,'LOCK',tmp_path/'registry.lock'):
        claim=registry.acquire('http://model:18600',8,'live-official-trial','tb21-native-request348')
        small=registry.snapshot(include_released_history=False)
        full=registry.snapshot()
        assert len(small['released'])==257 and special in small['released']
        assert len(full['released'])==601
        assert {r['token'] for r in full['released']}=={r['token'] for r in released+[special]}
        assert small['reservations'][0]['token']==claim['token']
        assert registry.acquire('http://model:18600',1,'overflow','conditional-action364') is None


def test_full_snapshot_does_not_duplicate_a_newly_archived_batch(tmp_path):
    path=tmp_path/'registry.json';archive=tmp_path/'registry.released.jsonl'
    historical=[dict(token=f'history{i}',kind='tb21-native-request348',released_at=f'{i:05}') for i in range(100)]
    recent=[dict(token=f'recent{i}',kind='tb21-native-request348',released_at=f'{i+100:05}') for i in range(600)]
    archive.write_text(''.join(json.dumps(r)+'\n' for r in historical))
    path.write_text(json.dumps(dict(reservations=[],released=recent,released_archive=str(archive),archived_release_count=100)))
    with patch.object(registry,'REGISTRY',path),patch.object(registry,'LOCK',tmp_path/'registry.lock'):
        full=registry.snapshot()
    assert len(full['released'])==700
    assert {r['token'] for r in full['released']}=={r['token'] for r in historical+recent}
