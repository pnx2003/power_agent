"""Canonical teacher-release -> own student rollouts -> author ProD training.

GPU stages run on the target machine. Existing inference servers are retained;
FSDP/LoRA use available memory and the temporary student server has its own port.
No published Qwen3-4B student pairs are reused for the Qwen3.5-35B student.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'third_party/paper_baselines_round400/ProD'


def execute(command,stage,directory,env):
    status=directory/'status.json'
    status.write_text(json.dumps(dict(stage=stage,phase='running',pid=os.getpid(),command=command),indent=2))
    with (directory/(stage+'.log')).open('a') as log:
        subprocess.run(command,check=True,cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT)


def checkpoint(directory,epoch):
    candidates=sorted(directory.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    if len(candidates)<epoch:raise RuntimeError('Required fixed-epoch checkpoint is missing')
    return candidates[epoch-1]


def main(args):
    directory=args.directory.resolve();directory.mkdir(parents=True,exist_ok=True)
    outputs=directory/'outputs';outputs.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(SOURCE/'src'),WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false')
    for key in list(env):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(key)
    # Released teacher trajectories and labels are training data, not target
    # benchmark test traces. Extract only the released teacher corpus.
    archive=SOURCE/'data/release/teacher_gpt-4.1_math.tar.gz'
    if not (outputs/'math/data/sft_gpt-4.1.json').exists():
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                parts=Path(member.name).parts
                if len(parts)<=1:continue
                member.name=str(Path(*parts[1:]))
                bundle.extract(member,outputs,filter='data')
    entry=str(ROOT/'scripts/prod_author_entry_round401.py')
    accelerate=directory/'accelerate.yaml'
    accelerate.write_text('''compute_environment: LOCAL_MACHINE
distributed_type: FSDP
mixed_precision: bf16
num_processes: 8
num_machines: 1
machine_rank: 0
main_training_function: main
fsdp_config:
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_transformer_layer_cls_to_wrap: Qwen3_5MoeDecoderLayer
  fsdp_sharding_strategy: FULL_SHARD
  fsdp_state_dict_type: FULL_STATE_DICT
  fsdp_use_orig_params: true
  fsdp_sync_module_states: true
  fsdp_cpu_ram_efficient_loading: true
''')
    launcher=[sys.executable,'-m','accelerate.commands.launch','--config_file',str(accelerate)]
    sft=directory/'sft'
    if not (directory/'sft_complete.json').exists():
        execute(launcher+[entry,'train_sft','--task','math','--model',args.model,
            '--output_root',str(outputs),'--output_dir',str(sft),'--batch_size','1',
            '--gradient_accumulation_steps','4','--seed','111'], 'train_sft',directory,env)
        (directory/'sft_complete.json').write_text(json.dumps(dict(checkpoint=str(checkpoint(sft,3)))))
    selected_sft=Path(json.loads((directory/'sft_complete.json').read_text())['checkpoint'])
    merged=directory/'sft_merged'
    if not (merged/'config.json').exists():
        execute([sys.executable,str(ROOT/'scripts/merge_prod_adapter_round401.py'),
            '--base',args.model,'--adapter',str(selected_sft),'--output',str(merged)],'merge_sft',directory,env)
    server=None
    try:
        import requests
        session=requests.Session();session.trust_env=False
        command=[args.serve_python,'-m','sglang.launch_server','--model-path',str(merged),
            '--served-model-name','Qwen35-SFT','--host','0.0.0.0','--port','18621','--tp-size','8',
            '--mem-fraction-static','0.20','--context-length','32768','--max-running-requests','2',
            '--reasoning-parser','qwen3','--tool-call-parser','qwen3_coder']
        with (directory/'sft_server.log').open('a') as log:
            server=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        for _ in range(180):
            if server.poll() is not None:raise RuntimeError('SFT inference server exited')
            try:
                if session.get('http://127.0.0.1:18621/health',timeout=3).status_code==200:break
            except requests.RequestException:pass
            time.sleep(5)
        else:raise RuntimeError('SFT server readiness timeout')
        common=['--task','math','--split','train','--output_root',str(outputs),'--tag','sft_qwen35']
        execute([sys.executable,entry,'rollout','--student-base-url','http://127.0.0.1:18621/v1',
            *common,'--backend','litellm','--model','openai/Qwen35-SFT','--prompt','short'],'student_rollouts',directory,env)
    finally:
        if server is not None:
            server.terminate();server.wait(timeout=60)
    for stage in ['judge','stagnation']:
        execute([sys.executable,entry,stage,*common],stage,directory,env)
    execute([sys.executable,entry,'build_prod_data','--task','math','--student_tag','sft_qwen35',
        '--output_root',str(outputs),'--seed','111'],'build_pairs',directory,env)
    trained=directory/'prod'
    execute(launcher+[entry,'train_prod','--task','math','--model',args.model,'--init_lora',str(selected_sft),
        '--data',str(outputs/'math/data/prod_sft_qwen35.json'),'--output_dir',str(trained),
        '--batch_size','1','--gradient_accumulation_steps','2','--lr','5e-6','--c0','0.5','--seed','111'],
        'train_prod',directory,env)
    final=directory/'prod_merged'
    execute([sys.executable,str(ROOT/'scripts/merge_prod_adapter_round401.py'),'--base',args.model,
        '--adapter',str(checkpoint(trained,2)),'--output',str(final)],'merge_prod',directory,env)
    (directory/'complete.json').write_text(json.dumps(dict(model_path=str(final),
        teacher='released GPT-4.1 math training trajectories',student='own Qwen3.5-35B SFT rollouts',
        correctness_judge='GLM-5.3; author judge prompts unchanged',fixed_sft_epoch=3,fixed_prod_epoch=2),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--model',default='/cpfs01/models/Qwen/Qwen3.5-35B-A3B')
    parser.add_argument('--serve-python',default='/usr/bin/python3')
    main(parser.parse_args())
