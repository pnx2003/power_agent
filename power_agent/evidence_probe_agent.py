"""One real diagnostic before an uncertain action; frozen native decoder stays intact."""
import asyncio
from dataclasses import replace
import json
import re
import shlex
import time

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from power_agent.practical_experience_mh import PracticalExperienceMH
from scripts.prototype_round25_same_slot_single_tail import SameSlotSingleTailPrototype


PROBE_SYSTEM = '''You may propose ONE short diagnostic for a terminal agent's unexecuted primary action.
Identify a concrete uncertainty about the current environment that changes which action should execute.
If none exists, return {"use_probe":false}. Preserve the original primary action as branch 0.
Return JSON: {"use_probe":true,"h0":"assumption under which the primary action is appropriate",
"h1":"alternative state requiring a different action","probe_cmd":"one read-only shell command",
"pattern0":"full-output regex for h0","pattern1":"full-output regex for h1",
"exit_ok":[0],"alt_cmds":["short alternative shell command ending in newline"]}.
Predictions must be fixed now before running the probe. Match the entire stripped combined stdout/stderr,
not a substring. Prefer a diagnostic that prints one distinctive literal label for each state and a separate
unknown label if it cannot determine the state. Do not use .* as a wildcard catch-all for errors. Empty
output may be represented by ^$ if it is genuinely informative. Handle missing diagnostic tools explicitly.
The probe must finish within two seconds, never mutate files/processes, never read hidden tests or grading.
Use the original task's actual paths/current working directory. Probe and alternatives must work with the
same current user's permissions and preserve existing builds and services. Alternative should change only
the warranted branch of the primary action, not restart the task. No probe inside alt_cmds. No value scores.
Return only JSON; fit within512 tokens. If meaningful predictions or a short alternative cannot fit, decline.'''


def branch_signal(text):
    text=text.lower()
    patterns=[r'check whether',r'verify whether',r'need to determine',
        r'assum(?:e|ing)[^\n.]{0,140}(?:installed|available|running|present|exists)',
        r'\bif\b[^\n.]{0,120}(?:installed|available|running|present|exists|missing)',
        r'(?:might|may|could)[^\n.]{0,100}(?:missing|installed|running|available)',
        r'(?:check|inspect|verify)[^\n.]{0,100}(?:dependencies|environment|configuration|version|format)']
    return any(re.search(pattern,text) for pattern in patterns)


def decision(proposal, output, exit_code):
    if exit_code not in proposal['exit_ok']:
        return dict(choice=0,reason='unexpected_exit',matches=[False,False])
    output=output.rstrip('\r\n')
    matches=[bool(re.fullmatch(proposal[key],output,re.DOTALL)) for key in ['pattern0','pattern1']]
    if sum(matches)!=1:
        return dict(choice=0,reason='ambiguous' if all(matches) else 'outside_predictions',matches=matches)
    return dict(choice=matches.index(True),reason='unique_precommitted_prediction',matches=matches)


def validate(proposal):
    if proposal.get('use_probe') is not True:
        return False
    for key in ['h0','h1','probe_cmd','pattern0','pattern1']:
        if not isinstance(proposal.get(key),str) or not proposal[key].strip():
            raise ValueError('Missing diagnostic field: '+key)
    re.compile(proposal['pattern0']);re.compile(proposal['pattern1'])
    if proposal['pattern0']==proposal['pattern1']:
        raise ValueError('Identical predictions cannot discriminate')
    if not isinstance(proposal.get('exit_ok'),list) or not proposal['exit_ok'] or any(type(x)is not int for x in proposal['exit_ok']):
        raise ValueError('Precommitted expected exit codes required')
    if not isinstance(proposal.get('alt_cmds'),list) or not proposal['alt_cmds'] or any(not isinstance(x,str)or not x.strip() for x in proposal['alt_cmds']):
        raise ValueError('A concrete alternative is required')
    return True


class EvidenceProbeAgent(PracticalExperienceMH):
    _sampling_deadline=SameSlotSingleTailPrototype._sampling_deadline
    _sample_cumulative=SameSlotSingleTailPrototype._sample_cumulative
    _profile_both_child_slots=SameSlotSingleTailPrototype._profile_both_child_slots

    def __init__(self,*args,probe_arm='targeted',**kwargs):
        if probe_arm not in ['targeted','withheld','baseline']:
            raise ValueError('Unknown probe arm')
        self.probe_arm=probe_arm
        self._protocol_seconds=510.;self._protocol_deadline=None;self._clock=time.monotonic
        self.prototype_record=dict(mode='evidence_probe_'+probe_arm,initial_head_selection=False)
        self._probe_consumed=False;self.probe_records=[]
        kwargs.update(sampling_mode='guide',sampling_budget_sec=600.,sampling_boundary_reserve_sec=90.,
            incumbent_generation_attempts=1,mh_timeout_retries=0,mh_finishing_reserve_tokens=1024)
        super().__init__(*args,**kwargs)
        if self._mcmc_steps:
            raise ValueError('This controller does not claim or execute MH')

    @classmethod
    def name(cls):return 'evidence-probe-agent'

    def version(self):return '2026.10.12-round43-publication-consistent-probe'

    def _sampling_target(self):return 'Frozen policy with one evidence-conditioned controller intervention; no invariant density or gain guarantee'

    async def _run_native_sample_cumulative(self,root_prompt,chat):
        return await super()._sample_cumulative(root_prompt,chat)

    async def _open_session(self,branches,index,cwd):
        if index!=0:raise ValueError('One live task branch only')
        await self._run_with_sampling_budget(self._profile_both_child_slots(branches),'probe_common_profile_bootstrap')
        return await self._run_with_sampling_budget(super()._open_session(branches,index,cwd),'probe_common_session_bootstrap')

    async def _select_action_response(self,state,chat,prompt,current,pending):
        if self.probe_arm=='baseline' or self._probe_consumed or pending or not state.turns:
            return current
        commands,complete,feedback,analysis,plan=self._parse(current)
        if complete or feedback.startswith('ERROR:') or not any(c.keystrokes.strip() for c in commands):
            return current
        signal_text='\n'.join([current.reasoning_content or '',analysis,plan])
        remaining=self.returned_budget.limit-self.returned_budget.used
        seconds=self._sampling_deadline-time.monotonic()
        if remaining<4096 or seconds<120 or not branch_signal(signal_text):
            return current
        self._probe_consumed=True
        record=dict(turn=len(state.turns)+1,arm=self.probe_arm,remaining_output_tokens=remaining,
            remaining_seconds=seconds,phase='precommitting',primary_raw_content=current.content,
            primary_reasoning=current.reasoning_content,primary_commands=[c.keystrokes for c in commands])
        self.probe_records.append(record)
        started=time.monotonic()
        try:
            payload=dict(original_task=self._task_instruction,current_public_feedback=prompt[-12000:],
                prior_interactions=[dict(commands=[c.keystrokes for c in t.commands],output=t.terminal_output[-2000:]) for t in state.turns[-3:]],
                unexecuted_primary=dict(analysis=analysis,plan=plan,commands=[c.keystrokes for c in commands]))
            response=await self._llm._client.post(self._llm.api_base.rstrip('/').removesuffix('/v1')+'/v1/chat/completions',
                timeout=20.,json=dict(model=self._llm.model_name.removeprefix('openai/'),temperature=0.,
                    seed=self._sampling_seed+20261042,max_tokens=512,chat_template_kwargs={'enable_thinking':False},
                    response_format={'type':'json_object'},messages=[dict(role='system',content=PROBE_SYSTEM),
                        dict(role='user',content=json.dumps(payload,ensure_ascii=False))]))
            response.raise_for_status();data=response.json();choice=data['choices'][0];usage=data['usage']
            charge=usage.get('completion_tokens')
            charge=charge if type(charge)is int and charge>=0 else 512
            record['auxiliary_budget_charge']=charge
            self.returned_budget.charge(charge)
            self._decode_ledger.charge(charge,False)
            text=choice['message'].get('content') or ''
            self._aux_responses.append(LLMResponse(content=text,model_name=self._llm.model_name,
                usage=UsageInfo(prompt_tokens=usage['prompt_tokens'],completion_tokens=usage['completion_tokens'],
                    cache_tokens=(usage.get('prompt_tokens_details')or{}).get('cached_tokens',0),cost_usd=0.)))
            record.update(auxiliary_content=text,auxiliary_usage=usage,unpriced_cost_placeholder=True)
            if choice['finish_reason']=='length':
                record['phase']='truncated_proposal_preserve_primary';return current
            proposal=json.loads(text)
            record['proposal']=proposal
            if not validate(proposal):
                record['phase']='no_concrete_diagnostic_preserve_primary';return current
            session=self._incumbent_session
            cwd=await self._cwd(session.environment)
            query='cd '+shlex.quote(cwd)+' && timeout 2s bash -o pipefail -c '+shlex.quote(proposal['probe_cmd'])
            outcome=await session.environment.exec(query,user=self._environment.default_user,timeout_sec=10)
            output=(outcome.stdout or '')+(outcome.stderr or '')
            selected=decision(proposal,output,outcome.return_code)
            record.update(phase='probe_executed',query=query,cwd=cwd,probe_output=output,
                probe_exit_code=outcome.return_code,decision=selected)
            actual_choice=selected['choice'] if self.probe_arm=='targeted' else 0
            record['actual_choice']=actual_choice
            current.extra=dict(current.extra or {},evidence_probe=record)
            if actual_choice==1:
                replacement=dict(analysis='A real diagnostic uniquely supported the precommitted alternative state: '+proposal['h1'],
                    plan='Execute the alternative in the same live environment.',
                    commands=[dict(keystrokes=command.rstrip('\n')+'\n',duration=1.) for command in proposal['alt_cmds']],task_complete=False)
                current.extra['controller_action_json']=json.dumps(replacement,ensure_ascii=False)
                record['selected_action_json']=current.extra['controller_action_json']
            record['probe_observation_visible_to_future_actor']=self.probe_arm=='targeted'
            return current
        except Exception as error:
            record.update(phase='diagnostic_failed_preserve_primary',error_type=type(error).__name__,error=str(error))
            return current
        finally:
            if 'auxiliary_budget_charge' not in record:
                record['auxiliary_budget_charge']=512
                self.returned_budget.charge(512)
                self._decode_ledger.charge(512,False)
                record['unreturned_usage_conservative_charge']=True
            record['seconds']=time.monotonic()-started
            self._proposal_spent_sec+=record['seconds']
            self._event('evidence_probe_attempt',**record)

    @staticmethod
    def _history_response(response):
        replacement=(response.extra or {}).get('controller_action_json')
        return replace(response,content=replacement) if replacement else response

    def _parse(self,response):
        return super()._parse(self._history_response(response))

    def _commit_planned_response(self,chat,prompt,response):
        return super()._commit_planned_response(chat,prompt,self._history_response(response))

    async def _advance_turn_in_branch(self,turn,session,pending_completion,**kwargs):
        observation,pending,terminal=await super()._advance_turn_in_branch(turn,session,pending_completion,**kwargs)
        record=(turn.response.extra or {}).get('evidence_probe')
        if record and self.probe_arm=='targeted' and 'probe_output' in record:
            evidence='Real diagnostic performed BEFORE the selected action:\n$ '+record['proposal']['probe_cmd']+'\n'+record['probe_output']+'\nExit status: '+str(record['probe_exit_code'])+'\n'
            turn.terminal_output=evidence+'\nFollowing terminal state:\n'+turn.terminal_output
            # Publication returns recorded terminal_output to the unchanged
            # Terminus transition. Derive the sampling prompt from EXACTLY
            # that same output instead of maintaining a second rendering.
            observation,pending,terminal=self._transition_after_turn(turn,turn.terminal_output,pending_completion)
            turn.observation=observation
            turn.pending_completion_after=pending
            turn.terminal=terminal
        return observation,pending,terminal

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['evidence_probe']=dict(arm=self.probe_arm,records=self.probe_records,
                opportunity_consumed=self._probe_consumed,returned_output_tokens=self.returned_budget.used,
                generation_ledger=self._decode_ledger.summary(),MH_claim=False,
                physical_primary_tokens_retained_for_compute=True,
                controller_action_surface_has_no_sampled_token_density=True)
