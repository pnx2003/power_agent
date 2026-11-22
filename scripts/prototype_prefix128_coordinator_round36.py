"""Isolated coordinator prototype, not installed on an actor or environment."""
import copy
import math


def absorbed(response,stop_ids):
    return (response.extra or {}).get('finish_reason')=='stop'or any(
        token in stop_ids for token in(response.completion_token_ids or []))


def continuation_kwargs(initial,response,seed,allowance):
    result=copy.deepcopy(initial);extra=response.extra or {};dual=extra['dual_logprobs']
    result.update(prefix_token_ids=list(response.completion_token_ids or []),
        prefix_base_logprobs=list(dual['base_logprobs']),
        prefix_proposal_logprobs=list(dual['proposal_logprobs']),
        prefix_target_logprobs=list(extra['target_logprobs']),
        seed=seed,max_new_tokens=allowance)
    return result


async def prefix_pair_response(model,initial,judge,selection_rng,*,cap=128,judge_reserve=256,native_continue=None):
    """One synthetic boundary coordinator; judge charges its own returned usage.

    No parser/chat commit/environment callback exists here. The future actor
    hook must supply a frozen fourth-boundary context and real budget/time gate.
    """
    original=copy.deepcopy(initial)
    # A future LLM subclass passes super().continue_action_response here so
    # internal primary/proposal/tail calls cannot re-enter its own interceptor.
    native_continue=native_continue or model.continue_action_response
    if original['prefix_token_ids']:
        raise ValueError('Prototype only intercepts the first request of response4')
    if original['max_new_tokens']<cap:
        raise ValueError('Protect boundaries whose original allowance is below128')
    current_kwargs=copy.deepcopy(original);current_kwargs['max_new_tokens']=cap
    current=await native_continue(**current_kwargs)
    proposal_kwargs=copy.deepcopy(current_kwargs);proposal_kwargs['seed']=original['seed']+104729
    proposal=await native_continue(**proposal_kwargs)
    score_current,score_proposal=await judge(current,proposal)
    log_ratio=score_proposal-score_current;log_u=math.log(max(selection_rng.random(),1e-300))
    accepted=log_u<min(0.,log_ratio)
    selected=proposal if accepted else current
    selected_seed=proposal_kwargs['seed']if accepted else current_kwargs['seed']
    selected_count=len(selected.completion_token_ids or [])
    # DiagnosticExperienceLLM already charged both actual prefix generations.
    # Return only physical RPC responses as accounting records. A final resumed
    # response has cumulative IDs but UsageInfo counts just its new suffix.
    if absorbed(selected,model.stop_token_ids):
        final=selected;physical_responses=[current,proposal]
        tail_request=None
    else:
        allowance=min(original['max_new_tokens']-selected_count,
            model.returned_budget.limit-model.returned_budget.used,
            model.max_tokens-selected_count)
        if allowance<=0:raise TimeoutError('Selected raw prefix retained; no budget to complete action')
        tail_request=continuation_kwargs(original,selected,selected_seed+selected_count,allowance)
        final=await native_continue(**tail_request)
        physical_responses=[current,proposal,final]
    return dict(final=final,current=current,proposal=proposal,selected=selected,
        accepted=accepted,log_uniform=log_u,log_ratio=log_ratio,
        physical_responses=physical_responses,tail_request=tail_request,
        chosen_raw_prefix_seed=selected_seed,judge_reserve=judge_reserve,
        tools_executed=0,original_chat_history_unchanged=initial==original)
