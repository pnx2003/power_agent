import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
import asyncio,json
from pathlib import Path
from power_agent.opus_action_coach_agent import request_opus_plan
async def main():
 result=await request_opus_plan(dict(original_task='Write /tmp/task/output.json with the sum of the integers in /tmp/task/input.txt using Python standard library.',observed_terminal_output='input.txt contains: 7 12 -4; output.json does not exist.',last_executed_commands=['cat /tmp/task/input.txt']),max_tokens=768,timeout=60)
 result.update(passed=result['stop_reason']=='end_turn' and bool(result['text']) and 0<result['output_tokens']<=768, Opus_API_calls=1, actor_API_calls=0, VM_calls=0,Fable_calls=0,full_task_gain_proven=False)
 Path('artifacts/opus_coach_actual_backend_probe_round51_20261013.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result))
asyncio.run(main())
