from types import SimpleNamespace

from power_agent.public_contract_audit_guide import PublicContractAuditGuide


def actor():
    obj=object.__new__(PublicContractAuditGuide);events=[]
    obj._event=lambda name,**kw:events.append((name,kw))
    obj._get_completion_confirmation_message=lambda output:'Observe '+output
    return obj,events


def turn(complete,commands):
    return SimpleNamespace(complete=complete,feedback='',sample_id='final',
        commands=[SimpleNamespace(keystrokes=x) for x in commands])


def test_completed_check_is_read_before_final_close_even_when_declared_done():
    obj,events=actor()
    prompt,pending,terminal=obj._transition_after_turn(turn(True,['python /tmp/public_check.py\n']),
        'AssertionError: wrong file contents',True)
    assert pending and not terminal and 'AssertionError' in prompt
    assert events[0][1]['commands_already_executed']


def test_empty_final_confirmation_can_close_and_first_completion_stays_pending():
    obj,events=actor()
    assert obj._transition_after_turn(turn(True,[]),'observed checks pass',True)==('observed checks pass',True,True)
    assert obj._transition_after_turn(turn(True,['test -e result\n']),'pass',False)==('Observe pass',True,False)
    assert not events


def test_repair_clears_completion_before_rechecking():
    obj,events=actor();obj._limit_output_length=lambda text:text
    assert obj._transition_after_turn(turn(False,['repair\n']),'repair output',True)==('repair output',False,False)
