"""Mechanism-only two continuations from one fourth-batch filesystem checkpoint.

No hidden reward is available to either actor. This adapter preserves the original
Guide policy and resource contract; it does not implement candidate selection.
"""
from __future__ import annotations
import asyncio,copy,json,shlex,time
from dataclasses import asdict
from pathlib import Path
from power_agent.practical_experience_mh import PracticalExperienceMH
from power_agent.artifact_mcmc_power import ArtifactMCMCPower, ArtifactCheckpoint
from power_agent.factorial_artifact_mcmc_power import ExactPolicyState
from research.agents.public_prefix_branch_smc_20260830 import _clone_chat
from power_agent.practical_experience_agent import action_counts

RESOURCE_FIELDS=('Memory','MemorySwap','NanoCpus','CpuQuota','CpuPeriod','CpusetCpus','PidsLimit')
CONTROL_FIELDS=('_stage','_sample_serial','_loop_counts','_loop_stop','_public_reviews',
 '_live_record','_sampling_deadline','_search_disabled_reason','_mh_timeouts',
 '_repair_rounds_used','_task_instruction','_experience_selection','_turn_count',
 '_proposal_spent_sec','_decode_ledger','_expected_prompt','_prompt_mismatches',
 '_prompt_mismatch_details','_branch_replay_mismatch_details')
def meaningful(turn):
    return bool(turn.observation and any(c.keystrokes.strip() for c in turn.commands))
def response_record(response):
    record=asdict(response)
    record['usage']=response.usage.model_dump(mode='json') if response.usage is not None else None
    return record
def public_history(turns):
    return [dict(sample_id=t.sample_id,input_prompt=t.input_prompt,
        response=response_record(t.response),commands=[dict(keystrokes=c.keystrokes,duration_sec=c.duration_sec) for c in t.commands],
        observation=t.observation,pending_completion_after=t.pending_completion_after,
        terminal=t.terminal,timeout_occurred=t.timeout_occurred) for t in turns]
def usage(responses):
    return {k:sum(getattr(r.usage,k,0) or 0 for r in responses if r.usage) for k in ('prompt_tokens','completion_tokens','cache_tokens','cost_usd')}
def controller_resources(actor):
    turns=list(getattr(getattr(actor,'_retained',None),'turns',[]))
    actions,polls=action_counts(turns)
    fields=('_meaningful_action_limit','_max_episodes','repeated_action_limit',
        'public_review_limit','public_review_max_tokens','_block_num','_block_size',
        '_incumbent_generation_attempts','_mh_timeout_retries','_mh_finishing_reserve_tokens',
        '_preserve_live_on_action_error','_require_restorable_turns','_final_candidate_selection')
    return dict(limits={name:getattr(actor,name,None) for name in fields},
        prefix_state=dict(retained_turns=len(turns),meaningful_actions=actions,empty_polls=polls,
            pending_completion_after=bool(turns and turns[-1].pending_completion_after),
            last_turn_terminal=bool(turns and turns[-1].terminal),
            loop_counts=copy.deepcopy(getattr(actor,'_loop_counts',{})),loop_stop=getattr(actor,'_loop_stop',None),
            public_reviews=getattr(actor,'_public_reviews',None),mh_timeouts=getattr(actor,'_mh_timeouts',None),
            repair_rounds_used=getattr(actor,'_repair_rounds_used',None),turn_counter=getattr(actor,'_turn_count',None)),
        scope='Actual controller limits/state; TotalDecodeExhausted alone does not identify token-cap exhaustion')

class PairedGuideCollector(PracticalExperienceMH):
    def __init__(self,*args,collection_enabled=True,collection_inherit_host_resources=False,collection_capture_batches=4,**kwargs):
        self._collection_args=args;self._collection_kwargs=dict(kwargs)
        super().__init__(*args,**kwargs)
        if self.sampling_mode!='guide' or self._mcmc_steps:
            raise ValueError('Collector requires unchanged guide with MH disabled')
        if not self._preserve_live_on_action_error or self._require_restorable_turns or self._final_candidate_selection:
            raise ValueError('Collector supports preserve-live, non-restorable, no-selector guide configuration only')
        self._collection_enabled=collection_enabled;self._pair_attempted=False
        if collection_capture_batches not in (0,4):raise ValueError('Declared collector boundaries are initial0 or completed4')
        self._collection_capture_batches=collection_capture_batches
        self._collection_inherit_host_resources=collection_inherit_host_resources
        self._secondary_task=None;self._secondary_actor=None;self._secondary_container=None
        self.collection=dict(status='waiting_for_initial_checkpoint' if collection_capture_batches==0 else 'waiting_for_fourth_batch',hidden_reward_online=False,
            collection_capture_batches=collection_capture_batches,
            primary_cost_included=True,process_memory_restored=False,
            task_split='benchmark_mechanism_validation_not_training',fit_allowed=False)
    def _collection_save(self):
        path=self.logs_dir.parent/'collection.json';path.write_text(json.dumps(self.collection,indent=2)+'\n')
    async def _resources(self,container):
        data=json.loads(await self._command('sudo docker inspect '+shlex.quote(container)))[0]
        return {k:data['HostConfig'].get(k) for k in RESOURCE_FIELDS}
    async def _open_session(self,branches,index,cwd):
        # External native tasks enforce CPU/memory on the original root. Native
        # branch helpers omit HostConfig, so copy the actual profile explicitly.
        # Disabled for the unchanged TB mechanism-validation configuration.
        if self._collection_inherit_host_resources:
            original=await self._resources(self._environment._container_name)
            if original['Memory']<=0 or original['NanoCpus']<=0:
                raise RuntimeError('External collector requires actual original CPU/memory limits')
            branch=branches.branch_containers[index]
            command='sudo docker update --cpus '+str(original['NanoCpus']/1e9)+' --memory '+str(original['Memory'])
            if original['MemorySwap']:
                command+=' --memory-swap '+str(original['MemorySwap'])
            if original['CpusetCpus']:
                command+=' --cpuset-cpus '+shlex.quote(original['CpusetCpus'])
            if original['PidsLimit'] is not None:
                command+=' --pids-limit '+str(original['PidsLimit'])
            await self._command(command+' '+shlex.quote(branch))
            actual=await self._resources(branch)
            self.collection.setdefault('enforced_branch_profiles',[]).append(dict(branch_index=index,expected=original,actual=actual))
            self._collection_save()
            if actual!=original:
                raise RuntimeError('Actual copied external branch HostConfig differs')
        return await super()._open_session(branches,index,cwd)
    async def _extend_exact_state(self,state,target_tokens,index,session,root_chat,root_prompt,seed,responses,retain):
        if retain:
            self._collection_current=(target_tokens,root_chat,root_prompt,seed,responses)
            if self._collection_enabled and self._collection_capture_batches==0 and not self._pair_attempted:
                if state.turns or state.partial is not None or self.returned_budget.used or responses:
                    raise RuntimeError('Initial capture must precede the first policy/model response')
                self._pair_attempted=True
                await self._capture_pair(self._branches,index,session,0,state.checkpoints[-1])
        return await super()._extend_exact_state(state,target_tokens,index,session,root_chat,root_prompt,seed,responses,retain)
    async def _save_checkpoint(self,branches,index,session,sample_id):
        turns=getattr(getattr(self,'_retained',None),'turns',[])
        if (not self._collection_enabled or self._collection_capture_batches!=4 or self._pair_attempted or sample_id==0
            or sum(meaningful(t) for t in turns)!=4 or not turns or not meaningful(turns[-1])):
            return await super()._save_checkpoint(branches,index,session,sample_id)
        self._pair_attempted=True
        return await self._capture_pair(branches,index,session,sample_id)
    async def _capture_pair(self,branches,index,session,sample_id,root_checkpoint=None):
        turns=getattr(getattr(self,'_retained',None),'turns',[])
        self.collection.update(status='capturing',prefix_turns=len(turns),prefix_sample_id=sample_id,
            prefix_used_tokens=self.returned_budget.used,original_token_limit=self.returned_budget.limit,
            original_deadline=self._sampling_deadline,capture_monotonic=time.monotonic(),
            primary_prefix_controller_resources=controller_resources(self))
        self._collection_save()
        checkpoint=None;primary_paused=False
        try:
            if index!=0:raise RuntimeError('Primary slot is not branch0')
            if turns and turns[-1].terminal:raise RuntimeError('Terminal at declared boundary; no next action')
            work=await self._pane_work(session)
            if work:raise RuntimeError('Fourth boundary has live task processes: '+repr(work))
            await self._environment._inspect_branch_parent(branches.branch_containers[index])
            shell=await self._environment._capture_idle_tmux_shell_state(branches.branch_containers[index],self.name(),branches.token+'-pairA')
            await session.get_incremental_output()
            self._turn_work=[]
            if root_checkpoint is not None:
                if not root_checkpoint.image:raise RuntimeError('Initial native root snapshot is unavailable')
                checkpoint=root_checkpoint
                self.collection['initial_existing_root_checkpoint_reused']=True
            else:
                checkpoint=await ArtifactMCMCPower._save_checkpoint(self,branches,index,session,sample_id)
            await self._environment._pause_branch_parent(branches.branch_containers[index]);primary_paused=True
            secondary_session=await self._fork_checkpoint(branches,1,checkpoint,await self._environment._inspect_branch_parent_hostname(branches.branch_containers[index]))
            shell_b=await self._environment._capture_idle_tmux_shell_state(branches.branch_containers[1],self.name(),branches.token+'-pairB')
            await secondary_session.get_incremental_output()
            difference=shell.differing_fields(shell_b)
            self.collection['shell_differing_fields']=difference
            self.collection['primary_resources']=await self._resources(branches.branch_containers[0])
            self.collection['secondary_resources']=await self._resources(branches.branch_containers[1])
            if difference:raise RuntimeError('Canonical shell mismatch: '+repr(difference))
            if self.collection['primary_resources']!=self.collection['secondary_resources']:
                raise RuntimeError('Actual branch HostConfig resources differ')
            target,root_chat,root_prompt,stage_seed,responses=self._collection_current
            kwargs=dict(self._collection_kwargs);kwargs['logs_dir']=self.logs_dir.parent/'secondary'/'agent';kwargs['logs_dir'].mkdir(parents=True,exist_ok=True)
            # Harbor supplies logs_dir by keyword. Reject positional ambiguity.
            if self._collection_args:raise RuntimeError('Collector requires keyword constructor arguments')
            worker=type(self)(collection_enabled=False,**kwargs)
            worker._environment=self._environment;worker._branches=branches
            for name in CONTROL_FIELDS:
                if hasattr(self,name):setattr(worker,name,copy.deepcopy(getattr(self,name)))
            worker._rng.setstate(self._rng.getstate())
            worker._sampling_seed=(self._sampling_seed+104729)%(2**31-1)
            worker._llm.configure_experience(self._llm.experience_guide,self._fixed_alpha,self._experience_beta)
            worker.returned_budget.used=self.returned_budget.used;worker._llm.returned_budget=worker.returned_budget
            worker._checkpoint_images=set();worker._live_images=dict(self._live_images)
            worker._saved_live_containers=set();worker._completed_candidates=[];worker._completed_candidate_count=0
            worker._completed_candidate_unique_count=0;worker._final_selection=None
            worker._execution_errors=[];worker._stop_reason='running';worker._sampling_error=None
            worker._incumbent_dirty=False;worker._incumbent_phase='idle';worker._publishing=False
            worker._speculative_environment_calls=0
            copied_turns=copy.deepcopy(turns);checkpoints=list(self._retained_checkpoints);checkpoints[-1]=checkpoint
            worker._retain(copied_turns,checkpoints,1)
            self.collection['secondary_prefix_controller_resources']=controller_resources(worker)
            self.collection['prefix_controller_resources_equal']=self.collection['primary_prefix_controller_resources']==self.collection['secondary_prefix_controller_resources']
            if not self.collection['prefix_controller_resources_equal']:
                raise RuntimeError('Actual copied controller limit/state differs at prefix')
            cloned=_clone_chat(root_chat);cloned._model=worker._llm
            # Prefix accounting is a state constraint. Suffix billing is separate.
            self.collection['prefix_rpc_usage']=usage(list(responses))
            self.collection['prefix_stage_target_tokens']=target
            self.collection['primary_stage_seed']=stage_seed
            self.collection['secondary_sampling_seed']=worker._sampling_seed
            self.collection['secondary_stage_seed']=worker._seed(worker._stage,0)
            self.collection['public_prefix_path']=str(self.logs_dir.parent/'collection-prefix.json')
            Path(self.collection['public_prefix_path']).write_text(json.dumps(dict(root_messages=root_chat.messages,root_prompt=root_prompt,turns=public_history(copied_turns)),indent=2)+'\n')
            self._secondary_actor=worker
            configure_pair=getattr(self,'_configure_collection_pair',None)
            if configure_pair is not None:configure_pair(worker)
            self.collection.update(status='paired_running',secondary_seed_offset=104729,
                fork_setup_seconds=time.monotonic()-self.collection['capture_monotonic'])
            self._secondary_task=asyncio.create_task(self._continue_secondary(worker,secondary_session,cloned,root_prompt,target,(stage_seed+104729)%(2**31-1)))
        except Exception as error:
            self.collection.update(status='pair_missing',missing_reason=f'{type(error).__name__}: {error}')
        finally:
            if primary_paused:await self._environment._unpause_branch_parent(branches.branch_containers[index])
            self._collection_save()
        return checkpoint if checkpoint is not None else await super()._save_checkpoint(branches,index,session,sample_id)
    async def _continue_secondary(self,worker,session,root_chat,root_prompt,target,seed):
        responses=[];started=time.monotonic()
        try:
            worker._exact_hostname=await self._environment._inspect_branch_parent_hostname(self._branches.branch_containers[1])
            state=ExactPolicyState(list(worker._retained.turns),list(worker._retained_checkpoints))
            # Complete the already active block rather than allocate a fresh block.
            state=await worker._extend_incumbent_exact_state(state,target,1,session,root_chat,root_prompt,responses)
            # The native guide loop carries partial policy tokens across stages.
            # Keep that exact local state; restarting _search_saved would discard it.
            while not (state.turns and state.turns[-1].terminal):
                if worker._block_num is not None and worker._stage>=worker._block_num:
                    raise RuntimeError('Configured block count exhausted before terminal')
                worker._stage+=1
                target=worker._exact_token_count(state)+worker._block_size
                state=await worker._extend_incumbent_exact_state(state,target,1,session,root_chat,root_prompt,responses)
            worker._stop_reason='terminal'
        except BaseException as error:
            worker._stop_reason=type(error).__name__
            self.collection['secondary_stop_error']=f'{type(error).__name__}: {error}'
            if worker._incumbent_dirty:
                self.collection['secondary_partial_action']=True
                # Mirror this profile's native primary interrupted-action publication.
                # The live container owns possibly executed commands; never label an
                # older transcript as its current state. No future tool is replayed.
                turn=worker._pending_action_turn
                worker._record_interrupted_turn(turn,session,error,'')
                worker._retain(worker._retained.turns+[turn],
                    worker._retained_checkpoints+[ArtifactCheckpoint(None,worker._retained_checkpoints[-1].cwd,turn.sample_id)],1)
            if isinstance(error,asyncio.CancelledError):raise
        finally:
            self.collection.update(secondary_actor_done=True,secondary_stop_reason=worker._stop_reason,
                secondary_actor_stop_monotonic=time.monotonic(),
                secondary_used_tokens=worker.returned_budget.used,secondary_suffix_usage=usage(responses),
                secondary_suffix_seconds=time.monotonic()-started,
                secondary_final_controller_resources=controller_resources(worker))
            history=worker.logs_dir.parent/'public-history.json'
            history.write_text(json.dumps(public_history(worker._retained.turns),indent=2)+'\n')
            self.collection['secondary_public_history']=str(history);self._collection_save()
    async def _promote(self,branches,index):
        if self._secondary_task is not None:
            await self._secondary_task
            if index!=0:raise RuntimeError('Cannot hand off secondary while primary selects branch1')
            source=branches.branch_containers[1];owned=source+'-collection-owned'
            await self._command('sudo docker rename '+shlex.quote(source)+' '+shlex.quote(owned))
            self._secondary_container=owned
            self.collection.update(secondary_container=owned,both_actors_done=True,
                primary_sampler_stop_monotonic=time.monotonic(),status='awaiting_official_verifiers',
                primary_final_controller_resources=controller_resources(self),
                primary_stop_reason=getattr(self,'_stop_reason',None),primary_sampling_error=getattr(self,'_sampling_error',None))
            self._collection_save()
        return await super()._promote(branches,index)
    async def _sample_cumulative(self,root_prompt,chat):
        try:return await super()._sample_cumulative(root_prompt,chat)
        finally:
            if self._secondary_task is not None and not self._secondary_task.done():
                self._secondary_task.cancel()
                try:await self._secondary_task
                except asyncio.CancelledError:pass
    async def cleanup_collection(self):
        if self._secondary_container:
            await self._command('sudo docker rm -f '+shlex.quote(self._secondary_container))
            self._secondary_container=None
            self.collection['secondary_cleanup_complete']=True;self._collection_save()
