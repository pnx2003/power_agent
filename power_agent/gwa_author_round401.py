"""Execute the complete author GWA engine; adapt only model I/O and action format.

Attention, generator, critic, arbitration, semantic entropy, STM compression,
LTM retrieval/update and the author's tick limits are retained. There is no
additional sampled action or best-of selection after the author's response.
"""
import asyncio
import copy
import json
from pathlib import Path
import sys
import types

SOURCE = Path(__file__).resolve().parents[1] / 'third_party/paper_baselines_round400/GWA'


class GWA:
    def __init__(self, *, directory, model, embedding_url, call, emit, action_schema,
                 response_max_tokens=80000):
        sys.path.insert(0, str(SOURCE))
        from config import GWAConfig
        from engine import CognitiveEngine
        from agents.base import P_SELF
        self.call, self.emit, self.loop = call, emit, None
        self.public_messages = []
        self.image_data=[]
        config = GWAConfig(api_base_url=embedding_url, api_key='local-embedding',
            chat_model=model, embedding_model='Qwen3-Embedding-4B',
            chroma_persist_dir=str(Path(directory) / 'chroma'),
            response_max_tokens=response_max_tokens)
        self.engine = CognitiveEngine(config)
        # The upstream demo seeds fictional cafes/bookshops. The deployment
        # scene is the real tool environment, supplied by the benchmark.
        self.engine.workspace.stm.compress('The current setting is the tool environment '
            'and task in CURRENT INPUT. Observations there describe the actual world. '
            'The next response must take a concrete task-directed environment action.')
        self.inflight = None
        # Route the original node prompts through the harness's metered client.
        # Only the response node receives the environment output-format suffix.
        for name in ['attention', 'generator', 'critic', 'meta', 'response', 'web_agent']:
            node = getattr(self.engine, name)

            def node_call(node_self, system_directive, user_content, temperature=.7,
                          max_tokens=2048, token_callback=None, node_name=name):
                directive = P_SELF + system_directive
                if node_name == 'response':
                    directive += '\nThe host consumes your response as an environment action. '
                    directive += 'Return exactly the required JSON action and no conversational wrapper. '
                    directive += 'Required action schema: ' + json.dumps(action_schema, ensure_ascii=False)
                payload = dict(messages=[dict(role='system', content=directive),
                    dict(role='user', content=user_content)], temperature=temperature,
                    max_tokens=max_tokens, chat_template_kwargs=dict(enable_thinking=False))
                if self.image_data:
                    payload['messages'][1]['content']=[dict(type='text',text=user_content)]+[
                        dict(type='image_url',image_url=dict(url=url)) for url in self.image_data]
                if node_name=='response':
                    payload['response_format']=dict(type='json_schema',json_schema=dict(
                        name='benchmark_action',schema=action_schema))
                async def perform():
                    result = await self.call(payload, 'gwa_' + node_name)
                    choice = result['choices'][0]
                    # The author BaseAgent returns the actual text even at
                    # its per-node cap; parsing/fallback belongs to the engine.
                    self.emit(dict(component=node_name, usage=result.get('usage', {}),
                                   finish_reason=choice['finish_reason']))
                    return choice['message'].get('content') or ''
                self.inflight = asyncio.run_coroutine_threadsafe(perform(), self.loop)
                return self.inflight.result()

            node.call = types.MethodType(node_call, node)

    async def respond_public(self,messages,tools):
        """Feed new public input once, as the author's stateful UI does."""
        from power_agent.paper_history_round455 import identity
        old=[identity(m) for m in self.public_messages]
        incoming=[identity(m) for m in messages]
        shared=0
        while shared<min(len(old),len(incoming)) and old[shared]==incoming[shared]:
            shared+=1
        if shared==len(old):
            new=messages[shared:]
        elif old and old[-1] in incoming:
            new=messages[incoming.index(old[-1])+1:]
        else:
            new=messages
        result=await self.respond(json.dumps(dict(messages=new,available_tools=tools,
            output_instruction='Return a JSON object with tool_calls [{name,arguments}], and optional content. '
                               'Use an empty tool_calls list for a final answer.'),ensure_ascii=False))
        self.public_messages=copy.deepcopy(messages)
        self.emit(dict(component='public_input_delta',incoming_messages=len(messages),new_messages=len(new)))
        return result

    async def respond(self, public_context):
        self.loop = asyncio.get_running_loop()

        def run():
            response = None
            for tick in self.engine.run(public_context):
                self.emit(dict(component='author_tick', tick=tick.tick, temperature=tick.T_gen,
                    entropy=tick.entropy, transition=tick.transition_tag,
                    candidates=tick.candidates, winning_thought=tick.winning_thought,
                    compressed=tick.compressed))
                if tick.final_response is not None:
                    response = tick.final_response
            if response is None:
                raise RuntimeError('GWA reached its author tick limit without an action response')
            return response
        try:
            return await asyncio.to_thread(run)
        except asyncio.CancelledError:
            self.engine.cancel()
            if self.inflight is not None:
                self.inflight.cancel()
            raise
