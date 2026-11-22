from dataclasses import asdict
from power_agent import progress_sampling_round355 as sampling
from power_agent.main_experiment_components_round404 import install
install(sampling)
from power_agent.clawarena_progress_round371 import ClawProgress
from power_agent.skills_params_round509 import Adapter as Main
from power_agent.skills_ablation_round552 import Adapter

def controller(mode):
 p=asdict(sampling.RECIPES['typed_adaptive_stall']);p.update(feedback_mode='expanded')
 return Adapter(Main(ClawProgress(p),dict(thought_anchor=.6,action_anchor=.6,delta=.6,presence=.3,window=2,precision=.4,action_cooling=.2)),mode)
def history(output='Error: command failed',identifier='a'):
 return [dict(role='user',content='task'),dict(role='assistant',tool_calls=[dict(id=identifier,function=dict(name='Bash',arguments='{}'))]),dict(role='tool',tool_call_id=identifier,content=output)]
def test_temperature_only_keeps_presence_at_reference():
 p=controller('temperature_only').plan(history());assert p['thought_parameters']['temperature']>.6;assert p['thought_parameters']['presence_penalty']==p['action_parameters']['presence_penalty']==0

def test_presence_only_keeps_both_temperatures_at_reference():
 p=controller('presence_only').plan(history());assert p['thought_parameters']['temperature']==p['action_parameters']['temperature']==.6;assert p['thought_parameters']['presence_penalty']>0

def test_fixed_intensity_does_not_track_accumulated_pressure():
 a=controller('no_adaptive');p=a.plan(history());q=a.plan(history(identifier='b'));assert p['state']['pressure']!=q['state']['pressure'];assert p['thought_parameters']==q['thought_parameters'] and p['action_parameters']==q['action_parameters']

def test_shared_phase_uses_one_distribution_for_both_channels():
 p=controller('shared_phase_parameters').plan(history());assert p['thought_parameters']==p['action_parameters'] and not p['split']

def test_untyped_error_removal_uses_exploration_for_precision_failures():
 p=controller('untyped_error_recovery').plan(history('main.c:7: error: expected semicolon'));assert p['thought_parameters']['temperature']>.6 and p['action_parameters']['temperature']>.4
