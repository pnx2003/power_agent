"""Predeclared low-anchor variants; recovery/feedback settings stay frozen."""
from dataclasses import replace

ANCHORS={'anchor_control414':(1.0,0.5),'anchor_t080_p000414':(0.8,0.0),
         'anchor_t060_p000414':(0.6,0.0)}


def install(module):
    original=module.RECIPES['ablate_error_types']
    for name,(temperature,presence) in ANCHORS.items():
        module.RECIPES[name]=replace(original,thought_temperature=temperature,
            action_temperature=temperature,thought_presence=presence,action_presence=presence)
