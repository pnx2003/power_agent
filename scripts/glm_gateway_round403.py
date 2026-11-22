"""Launch the frozen benchmark gateway with GLM's actual tokenizer/parsers."""
import os
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(os.environ.get('GLM403_GATEWAY_SOURCE',ROOT/'artifacts/glm_baselines_round403_20261027/gateway_source'))
sys.path.insert(0,str(SOURCE))
import scripts,power_agent
scripts.__path__=[str(SOURCE/'scripts'),*scripts.__path__]
power_agent.__path__=[str(SOURCE/'power_agent'),*power_agent.__path__]
runpy.run_module('scripts.research_sampling_gateway_round326',run_name='__main__')
