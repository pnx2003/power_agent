"""Single-path sparse next-token value guidance; no candidate continuations."""
import json
import math
import time

import httpx

from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM, FullActionSemanticTB21Agent
from power_agent.incremental_mcmc_power_smc import DualLogprobProposalLLM


def tilted_probabilities(log_probabilities, values, beta):
    logits = [p + beta*v for p,v in zip(log_probabilities,values,strict=True)]
    maximum = max(logits)
    weights = [math.exp(v-maximum) for v in logits]
    return [w/sum(weights) for w in weights]


def success_probability(a,b):
    maximum = max(a,b)
    return math.exp(a-maximum)/(math.exp(a-maximum)+math.exp(b-maximum))


class PrefixValueLLM(FullActionSemanticLLM):
    def __init__(self,*args,process_beta=4.,process_stride=256,process_top_k=8,**kwargs):
        super().__init__(*args,**kwargs)
        self.process_beta=float(process_beta)
        self.process_stride=int(process_stride)
        self.process_top_k=int(process_top_k)
        self.process_task=''
        self.process_observations=[]
        self.process_records=[]
        self.process_generation=0
        self.process_emit=lambda record:None
        self.process_deadline=None
        self.process_local_tokens=0

    async def _prefill(self,payload,usage):
        started=time.monotonic()
        timeout=120.
        if self.process_deadline:
            timeout=min(timeout,max(.1,self.process_deadline-started))
        try:
            response=await self._client.post(self.api_base.rstrip('/').removesuffix('/v1')+'/generate',json=payload,timeout=timeout)
        except httpx.TimeoutException as error:
            if self.process_deadline and time.monotonic()>=self.process_deadline:
                raise TimeoutError('Original task deadline reached during process-value prefill') from error
            raise
        response.raise_for_status()
        rows=response.json()
        if not isinstance(rows,list): rows=[rows]
        for row in rows:
            meta=row['meta_info']
            if meta['completion_tokens']!=0:
                raise RuntimeError('Value and next-token queries must be prefill-only')
            usage.add_meta(meta,request_kind='base_score',elapsed_sec=(time.monotonic()-started)/len(rows))
        return rows

    async def _next_tokens(self,context,usage):
        dummy=self.tokenizer.encode('A',add_special_tokens=False).ids[0]
        rows=await self._prefill(dict(input_ids=list(context)+[dummy],
            sampling_params=dict(max_new_tokens=0,temperature=1.,top_p=1.,top_k=-1),
            return_logprob=True,logprob_start_len=len(context)-1,top_logprobs_num=self.process_top_k),usage)
        # Predicting the dummy input, BEFORE that dummy was read.
        entries=rows[0]['meta_info']['input_top_logprobs'][-1]
        return [int(e[1]) for e in entries],[float(e[0]) for e in entries]

    def _critic_inputs(self,partial,candidates):
        payload=dict(task=self.process_task,observed_tool_results=self.process_observations)
        system=('Estimate eventual task success from the PUBLIC state and the UNFINISHED next response. '
            'You are a process value estimator. The response has not been executed. '
            'Assess whether continuing this exact prefix is likely to lead to satisfying the original task. '
            'Check alignment with task constraints and actual observed failures, not confident wording. '
            'Do not assume an intended command has run or an artifact is correct. '
            'A means likely eventual success; B means likely eventual failure. Output A or B only.')
        header='<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'
        header+=json.dumps(payload,ensure_ascii=False)+'\nUNFINISHED RESPONSE:\n'
        prefix=self.tokenizer.encode(header,add_special_tokens=False).ids+list(partial[-2048:])
        end=self.tokenizer.encode('\nEND UNFINISHED RESPONSE\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n',add_special_tokens=False).ids
        labels=[self.tokenizer.encode(x,add_special_tokens=False).ids for x in ['A','B']]
        assert all(len(x)==1 for x in labels)
        contexts=[prefix+[token]+end for token in candidates]
        return [context+label for context in contexts for label in labels],labels

    async def _values(self,partial,candidates,usage):
        inputs,labels=self._critic_inputs(partial,candidates)
        rows=await self._prefill(dict(input_ids=inputs,
            sampling_params=dict(max_new_tokens=0,temperature=1.,top_p=1.,top_k=-1),
            return_logprob=True,logprob_start_len=[len(x)-2 for x in inputs]),usage)
        scores=[]
        for i,row in enumerate(rows):
            lp,token,*_=row['meta_info']['input_token_logprobs'][-1]
            assert token==labels[i%2][0]
            scores.append(float(lp))
        return [success_probability(scores[i],scores[i+1]) for i in range(0,len(scores),2)],scores

    async def _generate_suffix_at_temperature(self,prefix_ids,max_new_tokens,usage,temperature):
        if not math.isclose(temperature,1.): raise ValueError('Round127 requires T=1')
        self.process_generation+=1
        generated,proposal,base=[],[],[]
        stopped=False
        while len(generated)<max_new_tokens and not stopped:
            if self.process_deadline and time.monotonic()>=self.process_deadline:
                raise TimeoutError('Original task sampling deadline reached during prefix guidance')
            width=min(self.process_stride,max_new_tokens-len(generated))
            ids,q,p,stopped=await super()._generate_suffix_at_temperature(list(prefix_ids)+generated,width,usage,temperature)
            generated.extend(ids);proposal.extend(q);base.extend(p)
            if stopped or len(generated)>=max_new_tokens: break
            if not ids: raise RuntimeError('Native continuation made no progress')
            candidates,log_p=await self._next_tokens(list(prefix_ids)+generated,usage)
            values,critic_lp=await self._values(generated,candidates,usage)
            ordinary=tilted_probabilities(log_p,values,0.)
            guided=tilted_probabilities(log_p,values,self.process_beta)
            uniform=self._rng.random()
            selected,cumulative=len(candidates)-1,0.
            for i,probability in enumerate(guided):
                cumulative+=probability
                if uniform<cumulative:
                    selected=i;break
            token=candidates[selected]
            record=dict(generation=self.process_generation,offset=len(generated),prefix_tail_ids=generated[-64:],
                candidate_token_ids=candidates,candidate_text=[self.tokenizer.decode([i],skip_special_tokens=False) for i in candidates],
                base_log_probabilities=log_p,top_k_base_mass=sum(math.exp(p) for p in log_p),
                process_values=values,critic_label_logprobs=critic_lp,base_probabilities_on_support=ordinary,
                guided_probabilities=guided,beta=self.process_beta,uniform=uniform,selected_index=selected,selected_token=token,
                distribution_TV=.5*sum(abs(a-b) for a,b in zip(ordinary,guided)),
                selected_before_tail_generation=True,alternative_tails_generated=0,candidate_commands_executed=0,locally_sampled_token=True)
            self.process_records.append(record);self.process_emit(record)
            generated.append(token);proposal.append(math.log(guided[selected]));base.append(log_p[selected])
            self.process_local_tokens+=1
            stopped=token in self.stop_token_ids
        return generated,proposal,base,stopped

    async def continue_action_response(self,*,prefix_target_logprobs=None,**kwargs):
        response=await DualLogprobProposalLLM.continue_action_response(self,**kwargs)
        response.extra['target_logprobs']=list(response.extra['dual_logprobs']['proposal_logprobs'])
        response.extra['dual_logprobs']['base_logprob_source']='native_T1_blocks_and_prefill_next_token_queries'
        return response


class PrefixValueAgent(FullActionSemanticTB21Agent):
    LLM_CLASS=PrefixValueLLM

    def __init__(self,*args,experiment_arm='process_value',**kwargs):
        if experiment_arm not in ('process_value','process_zero'): raise ValueError(experiment_arm)
        self.process_arm=experiment_arm
        kwargs['llm_kwargs']=dict(kwargs.get('llm_kwargs') or {},process_beta=4. if experiment_arm=='process_value' else 0.,process_stride=256,process_top_k=8)
        super().__init__(*args,experiment_arm='base80k',**kwargs)

    async def _run_agent_loop(self,initial_prompt,chat,original_instruction=''):
        self._llm.process_task=original_instruction or initial_prompt
        return await super()._run_agent_loop(initial_prompt,chat,original_instruction)

    def _context_for_state(self,root_chat,root_prompt,turns):
        result=super()._context_for_state(root_chat,root_prompt,turns)
        self._llm.process_observations=[dict(commands=[c.keystrokes for c in t.commands],output=t.terminal_output[-3000:]) for t in turns[-3:]]
        self._llm.process_deadline=self._sampling_deadline
        return result

    async def run(self,instruction,environment,context):
        def emit(record):
            with (self.logs_dir/'online_value_steps.jsonl').open('a') as stream:
                stream.write(json.dumps(record,ensure_ascii=False)+'\n')
        self._llm.process_emit=emit
        try: return await super().run(instruction,environment,context)
        finally:
            records=self._llm.process_records
            context.metadata['prefix_value_round127']=dict(arm=self.process_arm,beta=self._llm.process_beta,stride=256,top_k=8,
                guidance_steps=len(records),locally_sampled_tokens=self._llm.process_local_tokens,
                mean_distribution_TV=sum(r['distribution_TV'] for r in records)/len(records) if records else 0.,
                all_physical_output_charged=self.returned_budget.used,full_candidates_generated=0,alternative_environments=0,
                public_checks_or_official_tests_used_online=False,value_estimator='Frozen Qwen3.5 A/B conditional label probability; uncalibrated surrogate',
                support='Top8 only at sparse boundaries; ordinary T1 between boundaries',exact_RL_or_success_distribution_claim=False)

    def version(self): return '2026.10.16-round127-single-path-prefix-value-'+self.process_arm
