"""Causal fourth completed assistant response before its tool execution; CPU only."""
import re

def preaction4(ids,tokenizer):
    end_id=tokenizer.convert_tokens_to_ids('<|im_end|>')
    assistant=tokenizer.encode('<|im_start|>assistant\n',add_special_tokens=False)
    user_tool=tokenizer.encode('<|im_start|>user\n<tool_response>',add_special_tokens=False)
    separator=tokenizer.encode('\n',add_special_tokens=False)
    cursor=0;earlier=[];latest=None;reason=None;grader_at=None
    for idx in range(1,5):
        if idx>1:
            if ids[cursor:cursor+len(separator)]==separator:cursor+=len(separator)
            if ids[cursor:cursor+len(assistant)]!=assistant:
                reason='early_end_before_assistant4' if cursor>=len(ids) else 'unexpected_assistant_role_boundary';break
            cursor+=len(assistant)
        try:head_end=ids.index(end_id,cursor)
        except ValueError:reason='incomplete_assistant_response_before4';break
        raw=tokenizer.decode(ids[cursor:head_end],skip_special_tokens=False)
        if idx==4:
            latest=raw
            return {'available':True,'earlier_public_turns':earlier,'latest_action_raw':latest,
                    'unavailable_reason':None,'privileged_grader_at_prior_exchange':None,
                    'preaction4_response_token_end_exclusive':head_end+1,
                    'fourth_feedback_or_later_tokens_decoded':False}
        feedback_start=head_end+1
        if ids[feedback_start:feedback_start+len(user_tool)]!=user_tool:reason='missing_prior_corresponding_feedback';break
        try:feedback_end=ids.index(end_id,feedback_start)
        except ValueError:reason='incomplete_prior_corresponding_feedback';break
        wrapped=tokenizer.decode(ids[feedback_start:feedback_end+1],skip_special_tokens=False)
        match=re.fullmatch(r'<\|im_start\|>user\n<tool_response>(.*?)</tool_response>\n?<\|im_end\|>',wrapped,re.S)
        if match is None:reason='unexpected_prior_tool_feedback_wrapper';break
        feedback=match[1]
        if 'Test execution complete.'in feedback and 'Reward:'in feedback:reason='official_grader_before_fourth_action';grader_at=idx;break
        earlier.append({'exchange_index':idx,'assistant_raw':raw,'feedback_raw':feedback,
                        'semantics':'Actual original persistentbash or explicit harness feedback; no claim all calls executed',
                        'response_stream_span':{'assistant_start':cursor,'assistant_end_exclusive':head_end,'feedback_start':feedback_start,'feedback_end_exclusive':feedback_end+1}})
        cursor=feedback_end+1
    return {'available':False,'earlier_public_turns':earlier,'latest_action_raw':latest,
            'unavailable_reason':reason,'privileged_grader_at_prior_exchange':grader_at,
            'preaction4_response_token_end_exclusive':None,'fourth_feedback_or_later_tokens_decoded':False}
