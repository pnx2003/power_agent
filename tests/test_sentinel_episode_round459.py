import pickle
import time
from types import SimpleNamespace

from power_agent import sentinel_author_round401 as adapter
from derail.intervene.real_tool_rollback import CheckpointResult


def controller(tmp_path, monkeypatch, checkpoint=None):
    p=tmp_path/'monitor.pkl'
    p.write_bytes(pickle.dumps(dict(calibration=SimpleNamespace(monitor=None,theta=1),grounding=None)))
    calls=[]
    def scan(*args,**kwargs):
        calls.append(args[0][:])
        return checkpoint or CheckpointResult(k=0,outcome='not_triggered')
    monkeypatch.setattr(adapter,'compute_checkpoint_primary',scan)
    monkeypatch.setattr(adapter,'select_rung',lambda *a:'generic')
    monkeypatch.setattr(adapter,'repair_message',lambda *a,**k:'Re-check the evidence.')
    events=[]
    return adapter.Sentinel(p,'question one',events.append,episode_per_question=True),calls,events


def history():
    return [dict(role='system',content='harness'),dict(role='user',content='question one'),
        dict(role='assistant',content='inspect',tool_calls=[dict(id='read1',function=dict(name='Read',arguments='{"path":"x"}'))]),
        dict(role='tool',tool_call_id='read1',content='file contents')]


def test_next_claw_question_can_run_after_previous_recovery_halted(tmp_path,monkeypatch):
    s,scans,events=controller(tmp_path,monkeypatch);messages=history();s.prepare(messages)
    s.recovery_started=time.monotonic();s.recovery_calls=s.budget.max_extra_model_calls
    s.prepare(messages);assert s.halted
    messages += [dict(role='assistant',content='previous final answer'),dict(role='user',content='question two')]
    assert s.prepare(messages)==messages
    assert not s.halted and s.recovery_started is None and s.recovery_calls==0 and s.attempts==0
    assert s.objective=='question two' and not s.steps
    assert len([e for e in events if e['component']=='episode_started'])==2


def test_tool_attachment_does_not_reset_current_question(tmp_path,monkeypatch):
    s,_,_=controller(tmp_path,monkeypatch);messages=history();s.prepare(messages)
    s.recovery_started=time.monotonic();s.recovery_calls=3
    messages += [dict(role='user',content=[dict(type='text',text='Attachment for prior Read'),dict(type='image_url',image_url={'url':'public image'})])]
    s.prepare(messages)
    assert s.recovery_calls==3 and s.objective=='question one'


def test_author_checkpoint_is_selected_once_before_bounded_continuation(tmp_path,monkeypatch):
    checkpoint=CheckpointResult(k=1,outcome='normal',alarm_step=0)
    s,scans,events=controller(tmp_path,monkeypatch,checkpoint);messages=history();s.prepare(messages)
    messages += [dict(role='assistant',tool_calls=[dict(id='read2',function=dict(name='Read',arguments='{"path":"y"}'))]),dict(role='tool',tool_call_id='read2',content='new evidence')]
    s.prepare(messages)
    assert len(scans)==1 and s.attempts==1
    assert len([e for e in events if e['component']=='author_repair'])==1


def test_deterministic_regather_does_not_charge_a_model_call(tmp_path,monkeypatch):
    s,_,_=controller(tmp_path,monkeypatch);s.recovery_started=time.monotonic();s.after_regather()
    assert s.recovery_calls==0
    s.after_actor(100);assert s.recovery_calls==1


def test_real_fork_clears_prior_episode_halt_and_budget(tmp_path,monkeypatch):
    s,_,_=controller(tmp_path,monkeypatch);s.prepare(history())
    s.halted=True;s.attempts=2;s.recovery_started=time.monotonic();s.recovery_calls=12
    fork=history();fork[2]['tool_calls'][0]['id']='fork';fork[3]['tool_call_id']='fork'
    s.prepare(fork)
    assert not s.halted and s.attempts==0 and s.recovery_calls==0
