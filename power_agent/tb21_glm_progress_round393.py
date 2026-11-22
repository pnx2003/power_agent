"""GLM-5.3 native adapter; the round355 feedback controller is unchanged."""
import json
import time
from pathlib import Path
from jinja2 import Environment
from power_agent.tb21_registered_sampling_round335 import RegisteredTerminalLLM
from power_agent.tb21_progress_sampling_round355 import ProgressSamplingAgent
import power_agent.incremental_mcmc_power_smc as incremental

MODEL_PATH = Path('/cpfs01/models/zai-org/GLM-5.3')
_jinja = Environment(extensions=['jinja2.ext.loopcontrols'])
_jinja.filters['tojson'] = lambda value, **kw: json.dumps(value, ensure_ascii=False)
_template = _jinja.from_string((MODEL_PATH/'chat_template.jinja').read_text())
def render_glm_chat(messages):
    return _template.render(messages=messages, tools=[], add_generation_prompt=True)
# Every benchmark actor is an isolated process dedicated to this model.
incremental.render_qwen_chat = render_glm_chat

class GLMProgressLLM(RegisteredTerminalLLM):
    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        prior = list(self.phase_existing_reply_ids)
        cap = min(self.returned_budget.allowance(max_new_tokens), self.max_tokens-len(prior))
        self.phase_reply_serial = getattr(self, 'phase_reply_serial', 0) + 1
        role_stops = list(self.stop_token_ids)
        generated, target, proposal = [], [], []
        stopped = False
        split = (self.progress_controller.recipe.always_split or
                 self.progress_controller.recipe.action_mode != 'hot' and bool(self.progress_controller.remaining))
        try:
            while len(generated) < cap:
                current = prior + generated
                thinking = self.phase_think_end_id not in current
                params, phase = self.progress_controller.parameters(thinking)
                self.enable_code_recipe = True
                self.recipe_parameters = dict(params)
                self.stop_token_ids = role_stops + ([self.phase_think_end_id] if split and thinking else [])
                requested = cap-len(generated)
                ids, base, q, stopped = await self._glm_generate(
                     list(prefix_ids)+generated, requested, usage, params['temperature'])
                generated.extend(ids); target.extend(base); proposal.extend(q)
                natural = bool(ids and ids[-1] == self.phase_think_end_id)
                record = dict(reply_serial=self.phase_reply_serial, phase=phase,
                    mode=self.progress_controller.name, recovery=bool(self.progress_controller.remaining),
                    public_state=dict(self.progress_controller.last), parameters=params,
                    prefix_reply_tokens=len(current), requested_tokens=requested,
                    returned_tokens=len(ids), natural_thought_close=natural,
                    original_role_stop=any(t in role_stops for t in ids))
                self.phase_records.append(record); self.phase_emit(record)
                if not ids or any(t in role_stops for t in ids): break
                if split and thinking and natural: continue
                break
        finally:
            self.stop_token_ids = role_stops
        self._last_experience_scores = dict(new_target_logprobs=list(target), new_memory_logprobs=list(target),
            new_original_logprobs=None, original_score_requested=False,
            memory_score_source='actual progress-controlled policy', same_context_rescore_eliminated=True)
        return generated, target, proposal, stopped

    async def _glm_generate(self, prefix_ids, max_new_tokens, usage, temperature):
        params = dict(self.recipe_parameters, max_new_tokens=self.returned_budget.allowance(max_new_tokens),
            min_p=0., repetition_penalty=1., stop_token_ids=list(self.stop_token_ids),
            skip_special_tokens=False, no_stop_trim=True)
        started = time.monotonic()
        result = await self._post_generate(dict(input_ids=list(prefix_ids), require_reasoning=True,
            sampling_params=params, return_logprob=True, return_text_in_logprobs=False,
            logprob_start_len=max(len(prefix_ids)-1, 0)))
        meta = result['meta_info']
        usage.add_meta(meta, request_kind='proposal_generation', elapsed_sec=time.monotonic()-started)
        raw = meta['output_token_logprobs']
        ids = [int(r[1]) for r in raw]
        scores = [float(r[0]) for r in raw]
        self.returned_budget.charge(len(ids))
        record = dict(generation=len(self.recipe_records)+1, parameters=params, output_tokens=len(ids),
            reference='native GLM telemetry only; no density reconstruction or MH acceptance',
            extra_student_continuations=0, extra_scoring_forwards=0)
        self.recipe_records.append(record)
        self.recipe_emit(record)
        stopped = meta['finish_reason']['type']=='stop' or any(t in self.stop_token_ids for t in ids)
        return ids, scores, list(scores), stopped

    @staticmethod
    def _split_reasoning(raw):
        for marker in ('<|endoftext|>', '<|user|>', '<|observation|>'):
            raw = raw.replace(marker, '')
        return RegisteredTerminalLLM._split_reasoning(raw)

    async def call(self, *args, **kwargs):
        response = await super().call(*args, **kwargs)
        response.extra['dual_logprobs']['base_logprob_source'] = 'native_GLM_telemetry_not_post_filter_density'
        return response

    async def continue_action_response(self, **kwargs):
        response = await super().continue_action_response(**kwargs)
        response.extra['dual_logprobs']['base_logprob_source'] = 'native_GLM_telemetry_not_post_filter_density'
        return response

class GLMProgressAgent(ProgressSamplingAgent):
    LLM_CLASS = GLMProgressLLM

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata.get('code_recipe_round157', {}).update(
                actual_density='Not reconstructed; native telemetry only, no MH acceptance',
                model_family='GLM-5.3', chat_template=str(MODEL_PATH/'chat_template.jinja'))
