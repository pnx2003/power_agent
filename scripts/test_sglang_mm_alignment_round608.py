"""Exercise the installed embedding function on a cached-image plus fresh-video batch."""
import ast,enum,json,types
from pathlib import Path
import torch
D=Path('/cpfs01/pnx/power_agent/artifacts/qwen35_evidence_priority_round593_20261114/environment_repair607')
class Modality(enum.Enum):
 IMAGE=1
 VIDEO=2
 @classmethod
 def all(cls):return list(cls)
def load(path):
 function=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='embed_mm_inputs')
 module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),function],type_ignores=[])
 env=dict(torch=torch,Modality=Modality,flatten_nested_list=lambda xs:[a for x in xs for a in x])
 exec(compile(ast.fix_missing_locations(module),str(path),'exec'),env)
 return env

def run(path,cached_first):
 env=load(path)
 def item(mod):return types.SimpleNamespace(pad_value=1,offsets=[0],is_modality=lambda modality:modality==mod,mod=mod)
 def get(**kw):
  if cached_first and kw['embedding_items'][0].mod==Modality.IMAGE:return None,None,kw['input_ids']
  embedding=torch.tensor([[5.,5.,7.,7.],[5.,5.,7.,7.]])
  return embedding,torch.ones((2,1),dtype=torch.bool),kw['input_ids']
 env['get_embedding_and_mask']=get
 model=types.SimpleNamespace(deepstack_visual_indexes=[0],get_image_feature=lambda:None,get_video_feature=lambda:None,separate_deepstack_embeds=lambda x:(x[:,:2],x[:,2:]))
 embedding=torch.nn.Embedding(4,2);torch.nn.init.zeros_(embedding.weight)
 result=env['embed_mm_inputs']([types.SimpleNamespace(mm_items=[item(Modality.IMAGE),item(Modality.VIDEO)])],[0],[2],torch.tensor([0,1]),embedding,model,use_deepstack={Modality.IMAGE:True,Modality.VIDEO:True})
 assert torch.equal(result[0],torch.full((2,2),5.))
 assert torch.equal(result[1]['input_deepstack_embeds'],torch.full((2,2),7.))
 return result
old=D/'sglang_mm_utils_before608.py';new=Path('/sgl-workspace/sglang/python/sglang/srt/managers/mm_utils.py')
try:run(old,True)
except IndexError:reproduced=True
else:raise AssertionError('Original failure not reproduced')
run(new,True)
a=run(old,False);b=run(new,False)
assert torch.equal(a[0],b[0]);assert torch.equal(a[1]['input_deepstack_embeds'],b[1]['input_deepstack_embeds'])
proof=dict(original_crash_reproduced=reproduced,cached_then_fresh_modalities_fixed=True,existing_feature_values_preserved=True)
(D/'sglang_mm_alignment_validation608.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
