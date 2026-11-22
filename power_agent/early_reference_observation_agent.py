"""One public-reference measurement early, then the existing bounded checker."""
import base64
import json
from pathlib import Path
import shlex
import time

from power_agent.public_oracle_recovery_agent import PublicOracleRecoveryAgent


class EarlyReferenceObservationAgent(PublicOracleRecoveryAgent):
    def __init__(self,*args,audit_source_paths=None,**kwargs):
        self.reference_records=[];self._reference_consumed=False
        super().__init__(*args,**kwargs)
        self.audit_source_paths=list(audit_source_paths or (self.public_oracle or {}).get('source_paths',[]))
        self.final_source_audit=None

    @classmethod
    def name(cls):return 'early-reference-observation-agent'

    def version(self):return '2026.10.12-round47-early-reference'

    async def _measure_public_reference(self,session):
        config=dict(self.public_oracle,deadline_seconds=10)
        payload=base64.b64encode(json.dumps(config).encode()).decode()
        source=base64.b64encode(Path(__file__).with_name('public_oracle_checks.py').read_bytes()).decode()
        driver=f'''import base64,json
scope={{"__name__":"public_measurements"}}
exec(compile(base64.b64decode({source!r}),"public_oracle_checks.py","exec"),scope)
print(json.dumps(scope["measure_reference"](json.loads(base64.b64decode({payload!r})))))
'''
        started=time.monotonic()
        outcome=await session.environment.exec('python3 -c '+shlex.quote(driver),
            user=self._environment.default_user,timeout_sec=15)
        if outcome.return_code!=0:
            return dict(status='reference_measurement_unavailable',exit_code=outcome.return_code,
                error=(outcome.stderr or '')[-500:],transport_seconds=time.monotonic()-started)
        result=json.loads(outcome.stdout);result['transport_seconds']=time.monotonic()-started
        return result

    def _reference_receipt(self,result):
        pairs=result['measured_reference_pairs']
        if result['mode']=='binary_i32_f32':
            special=[r for r in pairs if r['ieee_class']!='finite']
            ordinary=[r for n in [0,1,-1]for r in pairs if r['input_int32']==n and r not in special]
            ordinary += [r for r in pairs if r not in special and r not in ordinary]
            pairs=special[:4]+ordinary
        else:
            pairs=[dict(input_text=r['input_text'],**({'output_text':r['output_text']}if'output_text'in r else{'output_hex':r['output_hex']}))for r in pairs]
        payload=dict(measured_reference_pairs=pairs[:10],full_branch_coverage_proven=False)
        prefix='\nPublic reference I/O measurements from actual executions (finite examples): '
        while payload['measured_reference_pairs']:
            text=prefix+json.dumps(payload,separators=(',',':'))
            tokens=len(self._llm.tokenizer.encode(text).ids)
            if tokens<=300:return text,tokens
            payload['measured_reference_pairs'].pop()
        return None,0

    async def _advance_turn_in_branch(self,turn,session,pending_completion,**kwargs):
        observation,pending,terminal=await super()._advance_turn_in_branch(turn,session,pending_completion,**kwargs)
        if (self._reference_consumed or not self.public_oracle or self.cegis_arm=='baseline'
            or not kwargs.get('record_transition',True) or turn.timeout_occurred
            or (turn.feedback and 'ERROR:' in turn.feedback)):
            return observation,pending,terminal
        self._reference_consumed=True
        if self._sampling_deadline-time.monotonic()<15:
            result=dict(status='not_attempted_insufficient_actor_clock',feedback_visible=False)
        else:
            try:result=await self._measure_public_reference(session)
            except Exception as error:result=dict(status='reference_measurement_unavailable',error=str(error))
        result.update(sample_id=turn.sample_id,arm=self.cegis_arm,
            actor_output_tokens_at_measurement=self.returned_budget.used,feedback_visible=False)
        if result.get('status')=='reference_measured'and self.cegis_arm=='feedback':
            receipt,tokens=self._reference_receipt(result)
            if receipt:
                result.update(feedback_visible=True,receipt_tokens=tokens,receipt_text=receipt)
                turn.terminal_output=receipt+'\n'+turn.terminal_output
                observation,pending,terminal=self._transition_after_turn(turn,turn.terminal_output,pending_completion)
                turn.observation=observation;turn.pending_completion_after=pending;turn.terminal=terminal
        self.reference_records.append(result)
        self._event('public_reference_observation',**result)
        return observation,pending,terminal

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            # Read-only artifact collection after policy execution. It enters
            # no model prompt and uses the existing publication reserve.
            if self.audit_source_paths:
                started=time.monotonic()
                driver='''import json,pathlib
result={}
for name in PATHS:
 p=pathlib.Path(name)
 if p.is_file():
  s=p.stat();content=p.read_text(errors="replace")
  result[name]={"exists":True,"mtime_ns":s.st_mtime_ns,"bytes":s.st_size,"content":content[:32000],"truncated":len(content)>32000}
 else:result[name]={"exists":False}
print(json.dumps(result))
'''.replace('PATHS',repr(self.audit_source_paths))
                try:
                    outcome=await environment.exec('python3 -c '+shlex.quote(driver),user=environment.default_user,timeout_sec=15)
                    self.final_source_audit=dict(status='collected'if outcome.return_code==0 else'unavailable',
                        sources=json.loads(outcome.stdout)if outcome.return_code==0 else{},seconds=time.monotonic()-started,
                        visible_to_actor=False,no_artifact_modified=True)
                except Exception as error:
                    self.final_source_audit=dict(status='unavailable',error=str(error),seconds=time.monotonic()-started)
            context.metadata['early_reference_observation']=dict(records=self.reference_records,
                opportunity_consumed=self._reference_consumed,reference_bytes_from_original_public_program=True,
                no_added_generated_tokens=True,reference_execution_time_charged_to_actor=True,
                final_source_audit=self.final_source_audit)
