"""Bounded counterexample feedback from explicitly public reference executables."""
import base64
import json
from pathlib import Path
import shlex
import time

from power_agent.evidence_probe_agent import EvidenceProbeAgent


EARLY_CANDIDATE_PROTOCOL='''
Work within the existing task budget. For a task with a public reference executable,
produce a minimal INDEPENDENT runnable candidate early, ideally within the first three
substantive actions, then refine it using measured behavior. Combine essential inspection
and a small batch of probes; avoid repeated reconnaissance before writing the candidate.
For raw binary stream protocols, use Python struct and one bulk invocation, not shell echo.
Do not run thousands of subprocess tests before the candidate passes a small check.
Keep each action JSON and reasoning concise so there is room to execute actual repairs.
All original task requirements still apply, including services and network configuration.
The delivered program must implement the transformation itself, never invoke the reference.
'''


class PublicOracleRecoveryAgent(EvidenceProbeAgent):
    def __init__(self,*args,cegis_arm='feedback',public_oracle=None,early_candidate_protocol=False,**kwargs):
        if cegis_arm not in ['feedback','withheld','baseline']:
            raise ValueError('Unknown counterexample arm')
        self.cegis_arm=cegis_arm
        self.public_oracle=public_oracle
        self.early_candidate_protocol=bool(early_candidate_protocol)
        self.oracle_records=[]
        self._oracle_versions=[]
        self._oracle_feedback_tokens=0
        self._oracle_attempts=0
        self._actions_without_candidate=0
        kwargs['probe_arm']='baseline'
        super().__init__(*args,**kwargs)

    @classmethod
    def name(cls):return 'public-oracle-recovery-agent'

    def version(self):return '2026.10.12-round46-early-candidate' if self.early_candidate_protocol else '2026.10.12-round45-public-oracle-counterexamples'

    async def _run_agent_loop(self,initial_prompt,chat,original_instruction=''):
        instruction=original_instruction or initial_prompt
        if self.early_candidate_protocol and self.public_oracle:
            initial_prompt+=EARLY_CANDIDATE_PROTOCOL
        return await super()._run_agent_loop(initial_prompt,chat,instruction)

    async def _public_check(self,session,check_allowed=True):
        config=dict(self.public_oracle,seed=self._sampling_seed+2026104500+len(self._oracle_versions),
            deadline_seconds=10,random_count=256 if self.public_oracle['mode']=='binary_i32_f32' else 64)
        payload=base64.b64encode(json.dumps(dict(config=config,versions=self._oracle_versions,check_allowed=check_allowed)).encode()).decode()
        source=base64.b64encode(Path(__file__).with_name('public_oracle_checks.py').read_bytes()).decode()
        # A side process sees the actual candidate filesystem. Neither its
        # stdout nor the witnesses enter the tmux pane in the withheld arm.
        driver=f'''import base64,json,pathlib
scope={{"__name__":"public_checker"}}
exec(compile(base64.b64decode({source!r}),"public_oracle_checks.py","exec"),scope)
p=json.loads(base64.b64decode({payload!r}))
c=p["config"]
v=scope["version"](c["candidate_path"])
ready=v is not None and (c["mode"]!="binary_i32_f32" or scope["os"].access(c["candidate_path"],scope["os"].X_OK))
if not p["check_allowed"]:
 r={{"status":"check_not_scheduled", "candidate_version":v}}
elif not ready or v in p["versions"]:
 r={{"status":"not_ready" if not ready else "same_version", "candidate_version":v}}
else:
 r=scope["check"](c)
 r["candidate_sources"]={{}}
 for name in c.get("source_paths",[]):
  path=pathlib.Path(name)
  if path.is_file():r["candidate_sources"][name]=path.read_text(errors="replace")[:32000]
r["candidate_ready"]=ready
print(json.dumps(r))
'''
        started=time.monotonic()
        outcome=await session.environment.exec('python3 -c '+shlex.quote(driver),
            user=self._environment.default_user,timeout_sec=15)
        if outcome.return_code!=0:
            return dict(status='checker_execution_unavailable',exit_code=outcome.return_code,
                error=(outcome.stderr or '')[-600:],seconds=time.monotonic()-started)
        result=json.loads(outcome.stdout)
        result['transport_seconds']=time.monotonic()-started
        return result

    def _feedback(self,result):
        # These are measured counterexamples, not generated test guesses.
        examples=[]
        for original in result['examples']:
            item=dict(original)
            if 'input_text' in item:
                value=item['input_text']
                if len(value)>48:
                    for width in [1,2]:
                        if len(value)%width==0 and value==value[:width]*(len(value)//width):
                            item.pop('input_text');item['input_text_repeat']=dict(text=value[:width],count=len(value)//width)
                            break
                expected=bytes.fromhex(item.pop('expected_output_hex'))
                actual=bytes.fromhex(item.pop('actual_output_hex'))
                index=next((i for i,(a,b)in enumerate(zip(expected,actual))if a!=b),min(len(expected),len(actual)))
                item.update(first_difference_byte_index=index,expected_output_length=len(expected),actual_output_length=len(actual),
                    expected_byte=expected[index]if index<len(expected)else None,actual_byte=actual[index]if index<len(actual)else None)
            examples.append(item)
        compact=dict(status=result['status'],mode=result['mode'],examples=examples,
            candidate_path=self.public_oracle['candidate_path'])
        prefix='\nPublic reference differential check found an actual mismatch. Repair the independent implementation; do not call the reference from the delivered program. '
        text=prefix+json.dumps(compact,separators=(',',':'))
        ids=self._llm.tokenizer.encode(text).ids
        while len(ids)>200 and len(compact['examples'])>1:
            compact['examples']=compact['examples'][:-1]
            text=prefix+json.dumps(compact,separators=(',',':'))
            ids=self._llm.tokenizer.encode(text).ids
        # A long text witness cannot be cut into a fake complete witness.
        if len(ids)>200:return None,0
        return text,len(ids)

    async def _advance_turn_in_branch(self,turn,session,pending_completion,**kwargs):
        observation,pending,terminal=await super()._advance_turn_in_branch(turn,session,pending_completion,**kwargs)
        if (self.cegis_arm=='baseline' or not self.public_oracle
            or not kwargs.get('record_transition',True) or turn.timeout_occurred
            or (turn.feedback and 'ERROR:' in turn.feedback)):
            return observation,pending,terminal
        check_allowed=(len(self._oracle_versions)<2 and self._oracle_feedback_tokens<400
            and self.returned_budget.limit-self.returned_budget.used>=1024
            and self._sampling_deadline-time.monotonic()>=20)
        if not check_allowed and (not self.early_candidate_protocol or self._sampling_deadline-time.monotonic()<5):
            return observation,pending,terminal
        self._oracle_attempts+=1
        try:
            result=await self._public_check(session,check_allowed=check_allowed)
        except Exception as error:
            result=dict(status='checker_transport_unavailable',error=str(error),error_type=type(error).__name__)
        result.update(sample_id=turn.sample_id,arm=self.cegis_arm,complete_before=turn.complete,
            actor_output_tokens_at_check=self.returned_budget.used,feedback_visible=False)
        self.oracle_records.append(result)
        if result.get('candidate_version') is not None and result['status']not in ['not_ready','same_version','check_not_scheduled']:
            self._oracle_versions.append(result['candidate_version'])
        receipt=''
        if self.early_candidate_protocol:
            ready=result.get('candidate_ready')
            if ready is not None:
                self._actions_without_candidate=0 if ready else self._actions_without_candidate+1
                receipt='\n[Candidate status: '+('RUNNABLE'if ready else'NOT RUNNABLE')+' at '+self.public_oracle['candidate_path']+']'
                if self._actions_without_candidate>=3:
                    receipt+='\n[Three or more executed actions without a runnable candidate. Produce the minimal independent candidate next, then refine it.]'
            receipt+='\n[Generated output tokens remaining: '+str(self.returned_budget.limit-self.returned_budget.used)+' of '+str(self.returned_budget.limit)+']'
            result['arm_symmetric_candidate_budget_receipt']=receipt
        if result['status']=='violation' and self.cegis_arm=='feedback':
            feedback,tokens=self._feedback(result)
            if feedback is not None:
                self._oracle_feedback_tokens+=tokens
                result.update(feedback_visible=True,feedback_tokens=tokens,feedback_text=feedback)
                if turn.complete:
                    turn.complete=False
                    replacement=dict(analysis=turn.analysis,plan=turn.plan,
                        commands=[dict(keystrokes=c.keystrokes,duration=c.duration_sec)for c in turn.commands],task_complete=False)
                    turn.response.extra=dict(turn.response.extra or {},controller_action_json=json.dumps(replacement))
                    result['completion_rescinded']=True
                turn.terminal_output=feedback+'\n\nFollowing terminal state:\n'+turn.terminal_output
        if receipt or result.get('feedback_visible'):
            turn.terminal_output=receipt+'\n'+turn.terminal_output
            observation,pending,terminal=self._transition_after_turn(turn,turn.terminal_output,pending_completion)
            turn.observation=observation;turn.pending_completion_after=pending;turn.terminal=terminal
        self._event('public_oracle_check',**result)
        return observation,pending,terminal

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['public_oracle_recovery']=dict(arm=self.cegis_arm,
                public_protocol=self.public_oracle,records=self.oracle_records,
                checks_attempted=self._oracle_attempts,distinct_versions=len(self._oracle_versions),
                feedback_tokens=self._oracle_feedback_tokens,hidden_grader_used_online=False,
                shared_early_candidate_protocol=self.early_candidate_protocol,
                finite_checks_are_not_universal_equivalence=True)
