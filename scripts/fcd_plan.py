"""Print the actual FCD thought/action sampling plan for a public conversation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',choices=['automationbench','skillsbench','clawarena'],required=True)
    parser.add_argument('--messages',type=Path,required=True,help='JSON list of conversation messages, or a chat request with messages')
    parser.add_argument('--config',type=Path,help='JSON sampling configuration, excluding task outcomes')
    parser.add_argument('--candidate',default='original',help='Recipe name when --config contains recipes')
    args=parser.parse_args()
    value=json.loads(args.messages.read_text());messages=value['messages'] if isinstance(value,dict) else value
    config=json.loads(args.config.read_text()) if args.config else {}
    if 'recipes' in config:config=config['recipes'][args.candidate]
    if args.benchmark=='automationbench':
        from power_agent.automation_qwen_params_round506 import Adapter
        from power_agent.automationbench_feedback_round468 import CONFIGS
        controller=Adapter(config or CONFIGS['auto_typed_balanced_p2468'])
    else:
        from power_agent.progress_sampling_round355 import RECIPES
        from power_agent.clawarena_progress_round371 import ClawProgress
        profile=asdict(RECIPES['ablate_error_types'])
        if args.benchmark=='skillsbench':
            from power_agent.skillsbench_feedback_signal_round310 import tool_error
            from power_agent.skills_params_round509 import Adapter
            controller=Adapter(ClawProgress(profile,error_detector=tool_error),config or dict(
                thought_anchor=.6,action_anchor=.6,delta=.6,presence=.3,window=2,precision=.4,action_cooling=.2))
        else:controller=ClawProgress(config or profile)
    print(json.dumps(controller.plan(messages),indent=2,ensure_ascii=False))

if __name__=='__main__':main()
