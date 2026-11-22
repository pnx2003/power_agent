"""Regression for keeping sampled public feedback in trajectory publication."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.execution_branch_sampling_round126 import ExecutionBranchAgent
from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticTB21Agent


async def main():
    parent = FullActionSemanticTB21Agent._handle_llm_interaction
    async def capture(self, chat, prompt, original_instruction='', session=None):
        return prompt
    FullActionSemanticTB21Agent._handle_llm_interaction = capture
    try:
        actor = object.__new__(ExecutionBranchAgent)
        actor._publishing = True
        actor._publish_index = 0
        saved = 'Actual observation\nIndependent public-input check: conflict_semantics=false'
        actor._selected_state = SimpleNamespace(turns=[SimpleNamespace(input_prompt=saved)])
        published = await actor._handle_llm_interaction(None, 'Old terminal-only prompt')
        assert published == saved
        actor._publishing = False
        assert await actor._handle_llm_interaction(None, 'live prompt') == 'live prompt'
        result = dict(passed=True, recorded_feedback_preserved=True,
                      live_prompt_unchanged=True, model_calls=0, VM_calls=0,
                      scope='Actual subclass dispatch at the publication interface; not an end-to-end task result.')
        (ROOT / 'artifacts/execution_publication_regression_round126_20261015.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result))
    finally:
        FullActionSemanticTB21Agent._handle_llm_interaction = parent


if __name__ == '__main__':
    asyncio.run(main())
