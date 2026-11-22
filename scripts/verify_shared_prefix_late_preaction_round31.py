"""Actual adapter hooks plus one persistent local shell, zero model/VM calls."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ['OPENAI_API_KEY']='offline-fixture-no-rpc'
for _key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
    os.environ.pop(_key,None)

import asyncio
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import shlex
import subprocess
import tempfile
import time
from types import SimpleNamespace

from power_agent.shared_prefix_late_preaction_mh import SharedPrefixLatePreActionMH,LocalActionPotentials
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.sampling_cost import DecodeLedger
from scripts.tmax_fourth_preaction_public_renderer_round31 import sections

ROOT=Path('/cpfs01/pnx/power_agent')


def response(command,tokens,status='complete'):
    return SimpleNamespace(content=json.dumps(dict(analysis='Actual fixture reasoning',plan='One step',
        commands=[dict(keystrokes=command,duration=.1)],task_complete=False)),
        reasoning_content='Actual fixture hidden reasoning',completion_token_ids=list(range(tokens)),
        extra=dict(generation_status=status,dual_logprobs=dict(base_logprobs=[-.2]*tokens,
            proposal_logprobs=[-.2]*tokens),target_logprobs=[-.2]*tokens))


class PersistentShell:
    def __init__(self):
        self.process=subprocess.Popen(['bash','--noprofile','--norc'],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        self.serial=0
    def execute(self,commands):
        self.serial+=1;marker=f'ROUND31_SHELL_END_{self.serial}'
        self.process.stdin.write('\n'.join(c.keystrokes for c in commands)+
            f"\nprintf '\\n{marker}\\n'\n");self.process.stdin.flush()
        lines=[]
        while True:
            line=self.process.stdout.readline()
            if line.rstrip('\n')==marker:return ''.join(lines)
            if not line:raise RuntimeError('Offline fixture shell unexpectedly exited')
            lines.append(line)
    def close(self):
        self.process.stdin.write('exit\n');self.process.stdin.flush();self.process.wait(timeout=5)


class ModelFixture:
    supports_experience_target=True
    experience_guide='Fixed fixture experience, never changed at selection'
    max_tokens=80000
    def __init__(self,actor,reply,mode='returned'):
        self.actor=actor;self.reply=reply;self.mode=mode;self.calls=[]
    async def continue_action_response(self,**kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if self.mode=='timeout':raise TimeoutError('Actual fixture timeout before returned response')
        self.actor.returned_budget.charge(len(self.reply.completion_token_ids))
        return self.reply


def new_fixture(template,reply,mode='returned'):
    actor=copy.copy(template);events=[]
    actor._event=lambda kind,**values:events.append(dict(event=kind,**values))
    actor.returned_budget=ReturnedTokenBudget(8192)
    actor._decode_ledger=DecodeLedger(proposal_token_limit=32768)
    actor._sampling_deadline=time.monotonic()+510
    actor._proposal_spent_sec=0.;actor._action_generation_serial=0
    actor._sample_serial=0
    actor._action_attempts=actor._action_accepts=actor._action_invalid=actor._action_timeouts=0
    actor._late_consumed=actor._late_armed=False;actor._late_score_seconds=0.
    actor._late_scorer_error=None;actor._late_scores=None;actor._aux_responses=[]
    actor._task_instruction='Preserve the first three effects and shell export, then execute only the selected fourth batch.'
    actor._llm=ModelFixture(actor,reply,mode)
    actor._rng=random.Random(2026103101)
    return actor,events


async def main():
    config=json.loads((ROOT/'artifacts/single_tail_q36_configs_round26_20261012/single-tail-heldout-task_000004_aeddda76-full_guide-q36-round26-20261012.json').read_text())
    kwargs=dict(config['agent']['kwargs'])
    for key in ('selector_mode','protocol_seconds','scorer_token_reserve','selection_seed'):kwargs.pop(key,None)
    template=SharedPrefixLatePreActionMH(logs_dir=ROOT/'artifacts/late_preaction_constructor_round31_20261012',
        model_name=config['agent']['model_name'],**kwargs)
    assert template._mcmc_steps==0 and not template._public_value_enabled
    assert template._action_proposal_tokens==2048 and template._mh_finishing_reserve_tokens==1024
    assert template._sampling_budget_sec==600 and template._sampling_boundary_reserve_sec==90
    with tempfile.TemporaryDirectory(prefix='late-preaction-round31-')as directory:
        path=Path(directory);trace=path/'trace';chosen=path/'chosen';unselected=path/'unselected'
        primary=response(f"printf 'PRIMARY\\n' >> {shlex.quote(str(trace))}; printf '%s' \"$ROUND31_EXPORT\" > {shlex.quote(str(unselected))}\n",5)
        proposal=response(f"printf 'SECONDARY\\n' >> {shlex.quote(str(trace))}; printf '%s' \"$ROUND31_EXPORT\" > {shlex.quote(str(chosen))}\n",7)
        actor,events=new_fixture(template,proposal);shell=PersistentShell();original_pid=shell.process.pid
        state=SimpleNamespace(turns=[],partial=None)
        chat=SimpleNamespace(_model=actor._llm,messages=[dict(role='system',content='Fixture original system')])
        prompt='The unchanged fourth-response public prompt'
        try:
            for i in range(3):
                actor._prepare_action_generation(state,chat._model,False)
                assert actor._action_domain_limit==0
                text=(f"export ROUND31_EXPORT='preserved-export'; "if i==0 else '')+f"printf 'PREFIX{i+1}\\n' >> {shlex.quote(str(trace))}\n"
                raw=response(text,10);commands,complete,_,_,_=actor._parse(raw)
                output=shell.execute(commands)
                actor.returned_budget.charge(10);actor._decode_ledger.charge(10,True)
                state.turns.append(SimpleNamespace(response=raw,commands=commands,complete=complete,
                    observation=output,terminal_output=output,pending_completion_after=False,
                    terminal=False,timeout_occurred=False))
            before_history=copy.deepcopy(chat.messages);before_prefix=trace.read_text()
            actor._prepare_action_generation(state,chat._model,False)
            domain=actor._action_domain_limit;deadline=actor._sampling_deadline
            assert domain==2048
            actor.returned_budget.charge(5);actor._decode_ledger.charge(5,True)
            scorer_calls=[]
            async def scorer(payload):
                scorer_calls.append(payload)
                assert len(payload['public_history_for_renderer'])==3
                assert not chosen.exists() and not unselected.exists()
                assert trace.read_text()==before_prefix
                rendered=[sections(payload['instruction'],payload['public_history_for_renderer'],c['canonical_head'])
                    for c in payload['candidates']]
                assert all('candidate_action'in x for x in rendered)
                assert all('terminal_keystrokes'in x['candidate_action']for x in rendered)
                assert all('preceding_public_history'in x and 'fourth_feedback'not in x for x in rendered)
                return LocalActionPotentials(primary=0.,proposal=8.)
            actor._late_scorer=scorer
            selected=await actor._select_action_response(state,chat,prompt,primary,False)
            assert selected is proposal and actor._action_attempts==1 and actor._action_accepts==1
            assert chat.messages==before_history and actor._sampling_deadline==deadline
            assert actor.returned_budget.used==42 and actor._decode_ledger.incumbent_tokens==35
            assert actor._decode_ledger.proposal_tokens==7
            request=chat._model.calls[0]
            assert request['prompt']==prompt and request['message_history']==before_history
            assert request['prefix_token_ids']==[] and request['max_new_tokens']==domain
            assert request['sampling_temperature']==1.
            assert not chosen.exists() and not unselected.exists()
            selected_turn=actor._turn_from_response(selected,prompt,123)
            assert selected_turn.seed==request['seed']
            shell.execute(actor._parse(selected)[0])
            assert trace.read_text()=='PREFIX1\nPREFIX2\nPREFIX3\nSECONDARY\n'
            assert chosen.read_text()=='preserved-export' and not unselected.exists()
            assert shell.process.pid==original_pid
            # A paid selected tail uses the original global budget and clock.
            actor.returned_budget.charge(3);actor._decode_ledger.charge(3,True)
            assert actor.returned_budget.used==45 and actor._sampling_deadline==deadline
            again=await actor._select_action_response(state,chat,prompt,primary,False)
            assert again is primary and len(chat._model.calls)==1
            accepted_case=dict(selected='proposal',same_persistent_shell_pid=True,
                original_three_effects_and_export_preserved=True,unselected_command_executions=0,
                proposal_calls=1,local_scorer_calls=len(scorer_calls),total_returned_tokens=45,
                original_prefix_tokens=30,primary_tokens=5,proposal_tokens=7,selected_tail_tokens=3,
                selected_seed_equals_actual_proposal_seed=True,fourth_feedback_excluded=True,
                generation_ledger=actor._decode_ledger.summary(),absolute_deadline_unchanged=True,
                actual_adapter_events=events)
        finally:shell.close()
        # Two ordinary safeguards: a returned partial is paid, a timeout is not retried.
        fallback=[]
        for mode in ('partial','timeout'):
            raw=response('printf never-execute\n',7,'length'if mode=='partial'else'complete')
            a,ev=new_fixture(template,raw,'timeout'if mode=='timeout'else'returned')
            a.returned_budget.charge(30);a._decode_ledger.charge(30,True)
            c=SimpleNamespace(_model=a._llm,messages=before_history)
            a._prepare_action_generation(state,c._model,False)
            a.returned_budget.charge(5);a._decode_ledger.charge(5,True)
            selected=await a._select_action_response(state,c,prompt,primary,False)
            assert selected is primary and len(c._model.calls)==1
            assert a.returned_budget.used==(42 if mode=='partial' else 35)
            assert a._late_scores is None
            fallback.append(dict(mode=mode,primary_preserved=True,proposal_calls=1,
                total_known_returned_tokens=a.returned_budget.used,
                lost_timeout_usage_unknown=(mode=='timeout'),no_retry=True,events=ev))
        early,ev=new_fixture(template,proposal)
        ended=SimpleNamespace(turns=[SimpleNamespace(terminal=True)],partial=None)
        early._prepare_action_generation(ended,early._llm,True)
        assert early._action_domain_limit==0 and not early._llm.calls
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,
        model_GPU_API_actor_VM_calls=0,actual_constructor_passed=True,
        constructor=dict(total_tokens=8192,proposal_cap=2048,finishing_reserve=1024,
            elapsed_sampling_seconds=510,publication_reserve_seconds=90,
            legacy_value_backend_disabled=True,legacy_value_requests=0,mcmc_steps=0),
        accepted_fixture=accepted_case,ordinary_fallbacks=fallback,early_terminal_skips_proposal=True,
        scope='Real adapter coordinator plus an actual local persistent bash shell. No native Tmux/AgentBay proof yet; no actor/model/hidden-verifier calls.',
        mathematical_boundary='Uncensored conditional independent MH only if r/q is constant on frozen short complete-valid domain; no equilibrium or full-budget reward gain claim')
    target=ROOT/'artifacts/shared_prefix_late_preaction_offline_review_round31_20261012.json'
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(target),passed=True,actual_constructor=True,
        actual_paid_fixture_tokens=45,chosen_only_tools=True,native_proof_pending=True)))


if __name__=='__main__':asyncio.run(main())
