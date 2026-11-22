"""Restore the paper's two-specialist pool for the nineteen non-audio scenarios."""
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
s=(R/'scripts/run_audio_completion_round552.py').read_text()
s=s.replace("ROOT/'scripts/experiment_gateway_round552.py'","ROOT/'scripts/experiment_gateway_round593.py'")
s=s.replace("ROOT/'artifacts/completion_rebalance_round433_20261031/audio_campaign/claw_template/thought05'","Path(job['claw_template_source579'])")
s=s.replace("config['model_pool']['omni']=read(RUN.parent/'qwen_gemma_rebalance_round478_20261101/gemma/validated_omni_config.json')","config['model_pool']['omni']=None")
s=s.replace("config['model_pool']['omni']['api_base']=job['omni_api_base552']","assert job['paper_non_audio_pool595'] and config['model_pool']['omni'] is None")
exec(compile(s,str(R/'scripts/run_audio_completion_round552.py'),'exec'),dict(__name__='__main__',__file__=str(R/'scripts/run_audio_completion_round552.py')))
