"""Keep deepstack entries aligned when a cached modality needs no new embedding."""
from pathlib import Path
import ast,json
P=Path('/sgl-workspace/sglang/python/sglang/srt/managers/mm_utils.py')
D=Path('/cpfs01/pnx/power_agent/artifacts/qwen35_evidence_priority_round593_20261114/environment_repair607')
old=P.read_text();backup=D/'sglang_mm_utils_before608.py'
if not backup.exists():backup.write_text(old)
needle='''            if use_deepstack.get(modality, None) and embedding is not None:
                embedding, deepstack_embedding = (
                    multimodal_model.separate_deepstack_embeds(embedding)
                )
                deepstack_embeddings += [deepstack_embedding]
            modalities += [modality]
'''
replacement='''            deepstack_embedding = None
            if use_deepstack.get(modality, None) and embedding is not None:
                embedding, deepstack_embedding = (
                    multimodal_model.separate_deepstack_embeds(embedding)
                )
            deepstack_embeddings += [deepstack_embedding]
            modalities += [modality]
'''
if needle in old:
 updated=old.replace(needle,replacement);compile(updated,str(P),'exec');P.write_text(updated)
else:assert replacement in old,'Unsupported multimodal feature collection'
print(json.dumps(dict(patched=True,retained_feature_alignment=True)))
