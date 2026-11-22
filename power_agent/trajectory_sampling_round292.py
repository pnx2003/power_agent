"""Single-path sampling ablations motivated by the saved failure trajectories."""
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
from power_agent.extended_error_recovery_round288 import RecoverySchedule
import power_agent.prefix_length_thought_recipe_round252 as length_policy


class UntruncatedRecoveryAgent(CodeRecipeAgent):
    def __init__(self,*args,experiment_arm='recovery_untruncated',**kwargs):
        if experiment_arm!='recovery_untruncated':raise ValueError(experiment_arm)
        super().__init__(*args,experiment_arm='native_stats',**kwargs)
        self.schedule=RecoverySchedule(1);self.modes=[]

    async def _advance_turn_in_branch(self,turn,session,pending_completion,**kwargs):
        result=await super()._advance_turn_in_branch(turn,session,pending_completion,**kwargs)
        if not getattr(self,'_publishing',False):
            mode=self.schedule.update(result[0]);penalty=1.5 if mode['recovery'] else 0.
            self._llm.enable_code_recipe=False
            self._llm.recipe_parameters=dict(temperature=1.,presence_penalty=penalty)
            self._llm.proposal_temperature=1.;self._proposal_temperature=self._incumbent_temperature=1.
            record=dict(sample_id=turn.sample_id,parameters=dict(temperature=1.,top_p=1.,top_k=-1,presence_penalty=penalty),**mode)
            self.modes.append(record);self._event('untruncated_recovery_mode',**record)
        return result

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['code_recipe_round157'].update(arm='recovery_untruncated',temperature=1.,top_p=1.,top_k=-1,presence_penalty=None,parameters_are_final_state=False)
            context.metadata['untruncated_recovery_round292']=dict(modes=self.modes,recovery_window=1,
                extra_forwards=0,alternate_paths=0,critic_calls=0,task_gain_proven=False)

    def version(self):return '2026.10.18-round292-recovery-untruncated'


class EarlyNativeThoughtAgent(length_policy.PrefixLengthThoughtAgent):
    def __init__(self,*args,experiment_arm='early_switch_2048',**kwargs):
        if experiment_arm not in ['early_switch_2048','native_thought_code_action']:raise ValueError(experiment_arm)
        # One actor/policy per trial process; the inherited stage generator reads this constant.
        length_policy.THINKING_BOUNDARY=2048 if experiment_arm=='early_switch_2048' else 0
        super().__init__(*args,experiment_arm='length_thought_native',**kwargs)
        self.length_thought_arm=experiment_arm

    def version(self):return '2026.10.18-round292-'+self.length_thought_arm
