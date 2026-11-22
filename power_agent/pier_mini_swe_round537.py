"""Run the official mini-swe loop externally against a Pier environment."""
import asyncio
from pathlib import Path

from pier.agents.base import BaseAgent

class MiniSweAgent(BaseAgent):
    def __init__(self,*args,api_base,step_limit=200,max_tokens=65536,**kwargs):
        super().__init__(*args,**kwargs)
        self.api_base=api_base
        self.step_limit=step_limit
        self.max_tokens=max_tokens

    @staticmethod
    def name():return 'mini-swe-agent-external'
    def version(self):
        from importlib.metadata import version
        return version('mini-swe-agent')
    async def setup(self,environment):pass

    async def run(self,instruction,environment,context):
        if context.metadata is None:
            context.metadata={}
        import yaml
        import minisweagent
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.environments.local import LocalEnvironment
        from minisweagent.models.litellm_model import LitellmModel
        loop=asyncio.get_running_loop()
        class RemoteEnvironment(LocalEnvironment):
            def execute(self,action,cwd='',timeout=None):
                result=asyncio.run_coroutine_threadsafe(
                    environment.exec(action['command'],cwd=cwd or '/app',timeout_sec=timeout or 180),loop).result()
                out=dict(output=(result.stdout or '')+(result.stderr or ''),returncode=result.return_code,exception_info='')
                self._check_finished(out)
                return out
            def serialize(self):
                return {'info':{'environment_type':'AgentBay/Pier official task container'}}
        path=Path(minisweagent.__file__).parent/'config/mini.yaml'
        config=yaml.safe_load(path.read_text())['agent']
        config.update(step_limit=self.step_limit,cost_limit=0)
        model=LitellmModel(model_name='openai/'+self.model_name,cost_tracking='ignore_errors',
            model_kwargs=dict(api_base=self.api_base,api_key='local-experiment',
                              max_tokens=self.max_tokens,timeout=1200))
        agent=DefaultAgent(model,RemoteEnvironment(cwd='/app',timeout=180),**config)
        self.logs_dir.mkdir(parents=True,exist_ok=True)
        try:
            outcome=await asyncio.to_thread(agent.run,instruction)
            context.metadata['mini_swe_external537']=dict(outcome=outcome,step_limit=self.step_limit,
                max_tokens=self.max_tokens,agent_prompt='official mini.yaml',official_instruction_unchanged=True)
        finally:
            agent.save(self.logs_dir/'mini-swe-agent.trajectory.json')
