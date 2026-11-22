"""A disconnected caller must not leave an unbounded author turn running."""
import ast,asyncio,os
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException

def test_original_provider_deadline_cancels_author_turn():
 source=Path('scripts/experiment_gateway_round552.py').read_text();namespace={}
 job=Path('artifacts/experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_gwa_author_s111/gateway_job.json').resolve()
 with patch.dict(os.environ,RESEARCH_JOB_FILE=str(job)):
  exec(source[:source.rindex('exec(compile(')],namespace)
  stage=namespace['s'];ns={};exec(stage[:stage.rindex('exec(compile(')],ns)
 node=next(n for n in ast.walk(ast.parse(ns['s'])) if isinstance(n,ast.AsyncFunctionDef) and n.name=='manager_deadline552')
 cancelled=[];events=[]
 async def actor(*args):
  try:await asyncio.sleep(10)
  finally:cancelled.append(True)
 class Core:
  @staticmethod
  def emit(name,value):events.append(value)
 scope=dict(asyncio=asyncio,os=os,core=Core,_manager_deadline552=actor)
 exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'deadline','exec'),scope)
 async def check():
  try:await scope['manager_deadline552'](None,None,None,{})
  except HTTPException as error:assert error.status_code==504
  else:raise AssertionError('Original deadline was not enforced')
 with patch.dict(os.environ,CATEAM_PROVIDER_TIMEOUT_SEC='0.01'):asyncio.run(check())
 assert cancelled and events[0]['error']=='OriginalProviderDeadlineExceeded'
