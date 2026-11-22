from power_agent.paper_history_round455 import PublicHistory


def conversation():
    messages=[dict(role='user',content='inspect files')]
    for i in range(3):
        messages.extend([dict(role='assistant',tool_calls=[dict(id=f'c{i}',function=dict(name='Read',arguments='{}'))]),
                         dict(role='tool',tool_call_id=f'c{i}',content=f'observation {i}')])
    return messages


def test_compacted_suffix_restores_real_prefix():
    ledger=PublicHistory();original=conversation();ledger.reconcile(original)
    restored,branch=ledger.reconcile([original[0]]+original[-2:])
    assert restored==original and not branch


def test_genuine_fork_does_not_import_future_observations():
    ledger=PublicHistory();original=conversation();ledger.reconcile(original)
    fork=original[:3]+[dict(role='assistant',tool_calls=[dict(id='fork',function=dict(name='Read',arguments='{}'))]),
                       dict(role='tool',tool_call_id='fork',content='different branch')]
    restored,branch=ledger.reconcile(fork)
    assert branch and restored==fork
    assert all(m.get('tool_call_id') not in ('c1','c2') for m in restored)


def test_provider_retry_preserves_exact_history():
    ledger=PublicHistory();original=conversation();ledger.reconcile(original)
    restored,branch=ledger.reconcile(original)
    assert restored==original and not branch
