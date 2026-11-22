"""Independent GLM-5.3 TerminalBench method run, seed111, official first-valid scoring."""
import json
import os
from pathlib import Path
import shutil
import sys
ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
R=ROOT/'artifacts/glm53_terminal_round393_20261027'
FROZEN=ROOT/'artifacts/progress_confirmation_round375_20261025/terminal_source'
SOURCE=R/'terminal_source'
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def prepare():
    if not (R/'plan.json').exists():
        shutil.copytree(FROZEN,SOURCE,ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
        shutil.copyfile(ROOT/'power_agent/tb21_glm_progress_round393.py',SOURCE/'power_agent/tb21_glm_progress_round393.py')
        for path in (SOURCE/'scripts').glob('*.py'):
            text=path.read_text().replace('sys.path.insert(0,str(ROOT))','sys.path.insert(0,str(Path(__file__).resolve().parents[1]))').replace('sys.path.insert(0, str(ROOT))','sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
            path.write_text(text)
        templates=json.loads((SOURCE/'templates.json').read_text())
        for template in templates.values():
            template['agent']['model_name']='openai/glm-5-fp8'
            template['agent']['kwargs']['llm_kwargs'].update(tokenizer_path='/cpfs01/models/zai-org/GLM-5.3',api_key_env='GLM145_API_KEY',stop_token_ids=[154820,154827,154829])
        write(SOURCE/'templates.json',templates)
        write(R/'endpoint_caps.json',{'endpoint_caps':{'109.22.128.145:8000':8}})
        registry=SOURCE/'scripts/shared_endpoint_actor_reservations.py'
        text=registry.read_text();i=text.index('CAP_CONFIG=');j=text.index('\n',i)
        registry.write_text(text[:i]+f'CAP_CONFIG=Path({str(R/"endpoint_caps.json")!r})'+text[j:])
        write(R/'plan.json',dict(model='GLM-5.3',served_model='glm-5-fp8',endpoint='http://109.22.128.145:8000',policy='typed_adaptive_stall',seed=111,tasks=sorted(templates),concurrency=8,method_source=str(FROZEN),chat_template='official default reasoning effort Max',scoring='first valid official outcome including failures; infrastructure retries only',budgets='unchanged from frozen TerminalBench templates'))
    return json.loads((R/'plan.json').read_text())
def main():
    plan=prepare()
    if '--prepare-only' in sys.argv:print(json.dumps(plan));return
    private=json.loads(Path('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json').read_text())
    from scripts import run_terminal_research_round335 as runner
    import power_agent.experiment_priority_round376 as priority
    priority.defer=lambda *a,**kw:False
    runner.campaign.D=R
    runner.ready_states=lambda:[plan['endpoint']]
    secondary=json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_secondary_round394.json').read_text())
    env=dict(os.environ,AGENTBAY_API_KEY=secondary['api_key'],AGENTBAY_KEY_IDS='9a2e2d,600b0c,580916,798cc7',
        AGENTBAY_KEY_SOFT_CAP='64',GLM145_API_KEY=private['key'],RESEARCH_BACKGROUND_JOB='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):env.pop(key,None)
    folder=R/'typed_adaptive_stall_s111'
    job=dict(id=folder.name,benchmark='terminalbench',policy=plan['policy'],seed=111,tasks=plan['tasks'],source_snapshot=str(SOURCE),agent_import_path='power_agent.tb21_glm_progress_round393:GLMProgressAgent',native_request_slot_admission=True,live_trial_limit=8,per_backend_live_trial_limit=8,attempt_limit=3)
    manifest=folder/'terminal_manifest.json'
    if manifest.exists():
        counts={}
        for row in json.loads(manifest.read_text())['rows']:counts[row['task']]=counts.get(row['task'],0)+1
        job['unstarted_attempt_offsets']=counts
    coverage=json.loads((ROOT/'artifacts/tb_image_probe_round396.json').read_text())['coverage']
    job['preloaded_image_tasks']=sorted(coverage['covered'])
    write(folder/'job.json',job)
    print(runner.run_job(folder,job,env,{}),flush=True)
if __name__=='__main__':main()
