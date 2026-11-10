"""Combine the original length policy with recovery, protecting action precision."""
import math
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent,CodeRecipeLLM
from power_agent.prefix_length_thought_recipe_round252 import PrefixLengthThoughtLLM
from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal

ARMS=('hybrid_full15','hybrid_thought15','hybrid_thought05')
BOUNDARY=8192


def stage_parameters(mode,recovery,thinking,prefix_tokens):
    if recovery and (thinking or mode=='hybrid_full15'):
        return dict(temperature=1.,top_p=.95,top_k=20,presence_penalty=.5 if mode=='hybrid_thought05' else 1.5)
    native=thinking and prefix_tokens>=BOUNDARY
    return dict(temperature=1. if native else .6,top_p=1. if native else .95,
        top_k=-1 if native else 20,presence_penalty=0.)


class HybridSamplingLLM(PrefixLengthThoughtLLM):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.hybrid_mode='hybrid_full15';self.feedback_recovery=False

    async def _generate_suffix_at_temperature(self,prefix_ids,max_new_tokens,usage,temperature):
        if not math.isclose(temperature,.6):raise ValueError('Hybrid continuation uses Code reference entry temperature')
        prior=list(self.phase_existing_reply_ids)
        cap=min(self.returned_budget.allowance(max_new_tokens),self.max_tokens-len(prior))
        self.phase_reply_serial=getattr(self,'phase_reply_serial',0)+1
        role_stops=list(self.stop_token_ids);generated=[];target=[];proposal=[];reply_stopped=False
        full=self.feedback_recovery and self.hybrid_mode=='hybrid_full15'
        try:
            while len(generated)<cap:
                current=prior+generated;thinking=self.phase_think_end_id not in current
                params=stage_parameters(self.hybrid_mode,self.feedback_recovery,thinking,len(current))
                requested=cap-len(generated)
                short=thinking and not self.feedback_recovery and len(current)<BOUNDARY
                if short:requested=min(requested,BOUNDARY-len(current))
                self.enable_code_recipe=params['top_k']==20
                self.recipe_parameters={k:params[k] for k in ['temperature','presence_penalty']}
                self.stop_token_ids=role_stops+([self.phase_think_end_id] if thinking and not full else [])
                stage=('recovery_full_reply' if full else 'recovery_thought' if thinking and self.feedback_recovery
                    else 'short_thought' if short else 'long_thought' if thinking else 'action')
                record=dict(reply_serial=self.phase_reply_serial,phase=stage,mode=self.hybrid_mode,
                    recovery=self.feedback_recovery,prefix_reply_tokens=len(current),parameters=params,
                    requested_tokens=requested,recipe_generation=len(self.recipe_records)+1)
                ids,base,q,stopped=await CodeRecipeLLM._generate_suffix_at_temperature(self,list(prefix_ids)+generated,requested,usage,params['temperature'])
                generated.extend(ids);target.extend(base);proposal.extend(q)
                role_stop=any(token in role_stops for token in ids);natural_close=bool(ids and ids[-1]==self.phase_think_end_id)
                record.update(returned_tokens=len(ids),natural_thought_close=natural_close,original_role_stop=role_stop)
                self.phase_records.append(record);self.phase_emit(record)
                if role_stop:reply_stopped=stopped;break
                if full:reply_stopped=stopped;break
                if thinking and natural_close:continue
                if short and not stopped and len(ids)==requested:continue
                reply_stopped=stopped;break
        finally:self.stop_token_ids=role_stops
        self._last_experience_scores=dict(new_target_logprobs=list(target),new_memory_logprobs=list(target),
            new_original_logprobs=None,original_score_requested=False,memory_score_source='actual hybrid feedback/length policy',same_context_rescore_eliminated=True)
        return generated,target,proposal,reply_stopped

    async def continue_action_response(self,**kwargs):
        result=await super().continue_action_response(**kwargs)
        result.extra['dual_logprobs']['base_logprob_source']='actual_hybrid_feedback_length_reference'
        return result


class HybridLengthFeedbackAgent(CodeRecipeAgent):
    LLM_CLASS=HybridSamplingLLM

    def __init__(self,*args,experiment_arm='hybrid_full15',**kwargs):
        if experiment_arm not in ARMS:raise ValueError(experiment_arm)
        self.hybrid_arm=experiment_arm
        super().__init__(*args,experiment_arm='code_recipe',**kwargs)
        self._llm.hybrid_mode=experiment_arm;self.signal=ScreenFeedbackSignal();self.hybrid_modes=[]

    async def _advance_turn_in_branch(self,turn,session,pending_completion,**kwargs):
        result=await super()._advance_turn_in_branch(turn,session,pending_completion,**kwargs)
        if not getattr(self,'_publishing',False):
            _,recovery,delta=self.signal.update(result[0]);self._llm.feedback_recovery=recovery
            record=dict(sample_id=turn.sample_id,recovery=recovery,public_delta=delta)
            self.hybrid_modes.append(record);self._event('hybrid_feedback_mode',**record)
        return result

    async def run(self,instruction,environment,context):
        self._llm.phase_emit=lambda record:self._event('hybrid_sampling_stage',**record)
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['code_recipe_round157'].update(arm=self.hybrid_arm,temperature=None,top_p=None,top_k=None,presence_penalty=None,parameters_are_final_state=False)
            context.metadata['hybrid_feedback_length_round295']=dict(arm=self.hybrid_arm,thinking_boundary=BOUNDARY,
                modes=self.hybrid_modes,stages=self._llm.phase_records,original_error_detector_unchanged=True,
                recovery_window=1,recovery_overrides_length_policy_for_thinking=True,natural_thinking_close_only=True,
                forced_boundary_tokens=0,extra_student_continuations=0,alternate_paths=0,critic_calls=0,
                hidden_feedback_used=False,task_gain_proven=False)

    def version(self):return '2026.10.18-round295-'+self.hybrid_arm
