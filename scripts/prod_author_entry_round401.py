"""Run author ProD modules; bridge Qwen3.5 loading and API transport only."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'third_party/paper_baselines_round400/ProD'
sys.path.insert(0,str(SOURCE/'src'))


def qwen35_loader():
    from transformers import AutoModelForCausalLM,AutoModelForImageTextToText
    original=AutoModelForCausalLM.from_pretrained
    def load(cls,path,*args,**kwargs):
        config=Path(path)/'config.json'
        kind=json.loads(config.read_text()).get('model_type','') if config.exists() else ''
        if kind.startswith('qwen3_5'):
            return AutoModelForImageTextToText.from_pretrained(path,*args,**kwargs)
        return original(path,*args,**kwargs)
    AutoModelForCausalLM.from_pretrained=classmethod(load)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['train_sft','train_prod','rollout','judge','stagnation','build_prod_data'])
    parser.add_argument('--student-base-url')
    parser.add_argument('--judge-private',type=Path,default=Path('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json'))
    args,remaining=parser.parse_known_args()
    sys.argv=[sys.argv[0],*remaining]
    if args.stage.startswith('train_'):qwen35_loader()
    module=importlib.import_module('prod.'+args.stage)
    if args.stage=='rollout' and args.student_base_url:
        from smolagents import CodeAgent,LiteLLMModel
        def build_agent(options,task_config):
            model=LiteLLMModel(model_id=options.model,api_base=args.student_base_url,
                api_key='local-student',max_tokens=module.MAX_TOKENS,temperature=0.,
                extra_body=dict(chat_template_kwargs=dict(enable_thinking=False)))
            return CodeAgent(tools=module.make_tools(options.task,options.retriever_port),model=model,
                max_steps=options.max_steps,additional_authorized_imports=task_config['authorized_imports'],
                instruction=task_config['instruction'],return_full_result=True,short_system_prompt=True)
        module.build_agent=build_agent
    if args.stage=='judge':
        import openai
        private=json.loads(args.judge_private.read_text())
        client=openai.OpenAI(base_url=private['base_url'],api_key=private['key'])
        # Reuse the author's judge prompts, structured schema and saved labels.
        module.JUDGE_MODEL='glm-5-fp8'
        openai.OpenAI=lambda **kwargs:client
        os.environ['OPENAI_API_KEY']=private['key']
    options=module.parse_args()
    module.main(options)
