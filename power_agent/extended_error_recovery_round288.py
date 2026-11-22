"""Trajectory-derived error coverage and bounded recovery persistence."""
import re
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
from power_agent.native_screen_feedback_recipe_round210 import native_feedback_profile
from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal

# Match actual terminal spellings missed in the saved compiler/test trajectories.
EXTENDED_ERROR = re.compile(
    r'^(?:FAIL(?:ED)?:(?:\s|$)|\S+:\d+(?::\d+)?:\s+(?:fatal\s+)?error:)', re.MULTILINE)


class RecoverySchedule:
    def __init__(self, window):
        self.signal=ScreenFeedbackSignal()
        self.window=window
        self.remaining=0

    def update(self, observation):
        _,old_error,delta=self.signal.update(observation)
        extra_error=bool(EXTENDED_ERROR.search(delta))
        detected=old_error or extra_error
        self.remaining=self.window if detected else max(0,self.remaining-1)
        return dict(recovery=self.remaining>0,original_error=old_error,
            extended_error=extra_error,error_detected=detected,
            remaining_recovery_replies=self.remaining,public_delta=delta)


class ExtendedErrorRecoveryAgent(CodeRecipeAgent):
    def __init__(self,*args,experiment_arm='extended_error_once',**kwargs):
        if experiment_arm not in ['extended_error_once','extended_error_sticky3']:
            raise ValueError(experiment_arm)
        self.recovery_arm=experiment_arm
        super().__init__(*args,experiment_arm='native_stats',**kwargs)
        self.recovery_schedule=RecoverySchedule(3 if experiment_arm.endswith('sticky3') else 1)
        self.extended_recovery_modes=[]

    async def _advance_turn_in_branch(self,turn,session,pending_completion,**kwargs):
        result=await super()._advance_turn_in_branch(turn,session,pending_completion,**kwargs)
        if not getattr(self,'_publishing',False):
            mode=self.recovery_schedule.update(result[0]);profile=native_feedback_profile(mode['recovery'])
            self._llm.enable_code_recipe=mode['recovery']
            self._llm.recipe_parameters={k:profile[k] for k in ['temperature','presence_penalty']}
            self._llm.proposal_temperature=1.
            self._proposal_temperature=self._incumbent_temperature=1.
            record=dict(sample_id=turn.sample_id,parameters=profile,**mode)
            self.extended_recovery_modes.append(record)
            self._event('extended_error_recovery_mode',**record)
        return result

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['code_recipe_round157'].update(arm=self.recovery_arm,
                parameters_are_final_state=False,parameters_vary_by_public_feedback=True,
                temperature=1.,top_p=None,top_k=None,presence_penalty=None)
            context.metadata['extended_error_recovery_round288']=dict(
                arm=self.recovery_arm,window=self.recovery_schedule.window,
                modes=self.extended_recovery_modes,default=native_feedback_profile(False),
                recovery=native_feedback_profile(True),extra_forwards=0,alternate_paths=0,
                critic_calls=0,hidden_feedback_used=False,task_gain_proven=False)

    def version(self):return '2026.10.18-round288-'+self.recovery_arm
