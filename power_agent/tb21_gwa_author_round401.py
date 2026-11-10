"""Full author GWA cognitive engine with the official TB action interface."""
import json

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent, CodeRecipeLLM
from power_agent.gwa_author_round401 import GWA
from power_agent.native_request_slots_round348 import native_request_slot
from power_agent.tb21_sentry_paper_round400 import SCHEMA


class GWATerminalLLM(CodeRecipeLLM):
    async def continue_action_response(self, **kwargs):
        if kwargs['prefix_token_ids']:
            raise RuntimeError('The GWA response node owns a whole action response')
        from transformers import AutoTokenizer
        if not hasattr(self, 'gwa_tokenizer'):
            self.gwa_tokenizer = AutoTokenizer.from_pretrained(self.gwa_tokenizer_path)
        usage = dict(prompt_tokens=0, completion_tokens=0, cache_tokens=0)
        final = {}

        async def call(payload, component):
            cap = self.returned_budget.allowance(payload['max_tokens'])
            if cap <= 0:
                raise RuntimeError('GWA exhausted the shared output budget')
            prefix = self.gwa_tokenizer.apply_chat_template(payload['messages'], tokenize=True,
                add_generation_prompt=True, enable_thinking=False,return_dict=False)
            if isinstance(prefix,dict) or hasattr(prefix,'keys'):prefix=prefix['input_ids']
            prefix=list(prefix)
            self.gwa_ordinal += 1
            body = dict(input_ids=prefix, return_logprob=True, logprob_start_len=len(prefix)-1,
                sampling_params=dict(temperature=payload['temperature'], top_p=1., top_k=-1,
                    max_new_tokens=cap, stop_token_ids=self.stop_token_ids,
                    skip_special_tokens=False, no_stop_trim=True,
                    sampling_seed=(self.gwa_seed*1000003+self.gwa_ordinal) % 2147483647))
            if component=='gwa_response':body['sampling_params']['json_schema']=json.dumps(SCHEMA)
            # The registered TB driver admits every _post_generate request.
            # Do not acquire a second nested slot for the same RPC.
            data = await self._post_generate(body)
            meta = data['meta_info']
            rows = meta['output_token_logprobs']
            ids, logps = [int(r[1]) for r in rows], [float(r[0]) for r in rows]
            self.returned_budget.charge(len(ids))
            counts = dict(prompt_tokens=meta.get('prompt_tokens',len(prefix)),
                          completion_tokens=len(ids), cache_tokens=meta.get('cached_tokens',0))
            for key in usage:
                usage[key] += counts[key]
            text = self.tokenizer.decode([i for i in ids if i not in self.stop_token_ids], skip_special_tokens=False)
            if component == 'gwa_response':
                final.update(prefix=prefix, ids=ids, logps=logps, content=text)
            self.gwa_emit(dict(component=component, usage=counts, parameters=body['sampling_params']))
            return dict(choices=[dict(finish_reason='stop' if meta['finish_reason']['type']=='stop' else 'length',
                                     message=dict(content=text))], usage=counts)

        self.gwa.call = call
        context = json.dumps(dict(messages=kwargs['message_history'] + [dict(role='user',content=kwargs['prompt'])],
            required_action_schema=SCHEMA), ensure_ascii=False)
        text = await self.gwa.respond(context)
        if not final:
            raise RuntimeError('GWA produced no response-node generation')
        logs = final['logps']
        self._last_experience_scores = dict(new_target_logprobs=logs, new_memory_logprobs=logs,
            new_original_logprobs=None, original_score_requested=False,
            memory_score_source='actual author GWA response-node policy; no MH or T1 comparison',
            same_context_rescore_eliminated=True)
        return LLMResponse(content=text, reasoning_content='', model_name=self.model_name,
            usage=UsageInfo(**usage, cost_usd=0.), prompt_token_ids=final['prefix'],
            completion_token_ids=final['ids'], logprobs=logs,
            extra=dict(finish_reason='stop', generation_status='complete', dual_logprobs=dict(
                proposal_logprobs=logs, base_logprobs=logs,
                base_logprob_source='actual GWA response policy', seed=kwargs['seed']),
                context_budget=dict(continuation_prefix_tokens=0)))


class GWATerminalAgent(CodeRecipeAgent):
    LLM_CLASS = GWATerminalLLM

    def __init__(self, *args, registered_policy=None, embedding_url='http://127.0.0.1:19851/v1', **kwargs):
        self.embedding_url = embedding_url
        super().__init__(*args, experiment_arm='native_stats', **kwargs)
        self._llm.gwa_seed = int(kwargs.get('sampling_seed',111))
        self._llm.gwa_ordinal = 0
        self._llm.gwa_tokenizer_path = kwargs['llm_kwargs']['tokenizer_path']

    async def run(self, instruction, environment, context):
        def emit(event):
            with (self.logs_dir / 'gwa_author_round401.jsonl').open('a') as stream:
                stream.write(json.dumps(event, ensure_ascii=False)+'\n')
        self._llm.gwa_emit = emit
        self._llm.gwa = GWA(directory=self.logs_dir / 'gwa_memory', model=self._llm.model_name,
            embedding_url=self.embedding_url, call=None, emit=emit, action_schema=SCHEMA)
        # Preflight embeddings; the upstream engine tolerates errors, but a
        # purported semantic-entropy baseline must actually have embeddings.
        self._llm.gwa.engine.workspace.ltm.embed(['embedding preflight'])
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['gwa_author_round401'] = dict(author_engine=True,
                extra_action_sample=False, embedding_url=self.embedding_url,
                response_prompt_adaptation='benchmark JSON action schema',
                all_auxiliary_tokens_charged=True)
