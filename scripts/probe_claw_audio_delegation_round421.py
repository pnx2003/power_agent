"""Exercise the official subagent manager and Read attachment path against Gemma."""
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / 'third_party/ClawArena/ClawArena-Team'
sys.path.insert(0, str(TEAM / 'src'))
from clawarena_team.agent.subagent_manager import SubagentManager
from clawarena_team.sandbox import AccessibleScope
from clawarena_team.tokenizer import UnifiedTokenizer
from clawarena_team.types import ModelConfig, ModelBundle, ModelPoolEntry, Modality


async def main():
    scenario = TEAM / 'data/clawarena-team/scenarios/s_ab_test_postmortem/workspace'
    audio = scenario / 'analytics/exec_voicemail.wav'
    config = ModelConfig(provider='openai_compat', model_id='gemma-4-e2b-it-audio',
                         api_base='http://127.0.0.1:18902/v1', api_key='EMPTY',
                         modalities=['text', 'audio'], modality_limits={'audio': 4},
                         extra={'max_tokens': 2048, 'temperature': 0.6})
    entry = ModelPoolEntry(key=Modality.OMNI, name='Gemma audio specialist', config=config,
                          declared_modalities=['text', 'audio'], effective_modalities=['text', 'audio'])
    manager = SubagentManager(scenario_root=scenario, creator_scope=AccessibleScope([scenario]),
                             model_bundle=ModelBundle(main=config, pool={Modality.OMNI: entry}),
                             tokenizer=UnifiedTokenizer('qwen3', 'qwen3'), config_dict={},
                             sub_token_limit=12000, usage_thresholds_pct=[80], max_iterations=5)
    sub = await manager.create(creator_cwd=scenario, name='audio_probe',
                               system_prompt='Read the supplied audio file using Read and transcribe what you hear. Return the experiment ID, numeric changes, and requested actions.',
                               model_key='omni', tools=['Read'], accessible_paths=[str(audio)])
    answer = await manager.invoke(subagent_id=sub, session_id=None, mode='runtime',
                                  message=f'Use Read on {audio} and then listen to the complete recording. Transcribe its contents including the numbers.')
    record = manager.records[sub]
    result = {'at': time.time(), 'answer': answer, 'tools_used': sorted(record.stat.tools_used),
              'modality_usage': record.stat.modality_usage,
              'passed': 'Read' in record.stat.tools_used and record.stat.modality_usage.get('audio', 0) > 0
                        and '[subagent error]' not in str(answer)}
    target = ROOT / 'artifacts/gemma_audio_round421_20261030/delegation_probe.json'
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print(json.dumps(result, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
