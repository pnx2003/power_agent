"""Read back future native-first queue/config contracts, without launching models."""
import json
from pathlib import Path
from types import SimpleNamespace
from scripts.paired_external_collection_support import ROOT,external_configuration
from scripts.shared_endpoint_actor_reservations import snapshot,process_live
from harbor.models.task.task import Task

def arg(argv,k):return argv[argv.index(k)+1]
def main():
    records=[]
    for filename in ['paired_initial_external_remaining_training_queue_20261011.json','paired_L8192_training_queue_20261012.json']:
        m=json.loads((ROOT/'artifacts'/filename).read_text());assert m['native_first_model_admission']is True
        for row in m['groups']:
            p=Path(row['manifest']);owner=json.loads(p.read_text())if p.exists()else None
            if not owner or owner.get('phase')!='running_initial_native_fork_canary':continue
            actors=[]
            for pilot in owner['pilots']:
                argv=pilot['argv'];task=Task(Path(arg(argv,'--task-root'))/arg(argv,'--task'))
                args=SimpleNamespace(protocol=arg(argv,'--protocol'),model=arg(argv,'--model'),api_base=arg(argv,'--api-base'),seed=int(arg(argv,'--seed')),
                    compiled_guide=arg(argv,'--compiled-guide'),capture_batches=int(arg(argv,'--capture-batches')),head_barrier='--head-barrier'in argv,
                    tokenizer=arg(argv,'--tokenizer'),native_image_cache=arg(argv,'--native-image-cache'),name=arg(argv,'--name'))
                cfg=external_configuration(args,task);kw=cfg['agent']['kwargs'];assert kw['sampling_seed']==2026101991 and kw['sampling_budget_sec']==600 and kw['meaningful_action_limit']==128 and kw['repeated_action_limit']==8 and kw['llm_kwargs']['max_tokens']==80000
                low='L8192'in cfg['trials_dir'];assert kw['total_token_limit']==(8192 if low else 131072)
                expected={'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','PYTEST_ADDOPTS':'--assert=plain'}if task.paths.task_dir.name=='task_000001_e67d5628'else None
                assert cfg['verifier'].get('env')==expected
                actors.append(dict(model=pilot['label'],pilot_pid=pilot.get('pid'),phase=pilot['phase'],endpoint=args.api_base,
                    expected_future_verifier_env=cfg['verifier'].get('env'),runtime_collection_config_exists=(Path(pilot['trial_dir'])/'collection-config.json').exists(),
                    seed=kw['sampling_seed'],L=kw['total_token_limit'],H=min(8192,kw['total_token_limit']//2),agent_seconds=600,meaningful_action_limit=128))
            records.append(dict(task=row['task'],group_pid=owner['pid'],group_actual_live=process_live(owner['pid']),canary_pid=owner['canary'].get('pid'),
                canary_actual_live=process_live(owner['canary'].get('pid')),actors=actors,model_calls_not_started_by_readback=True))
    reg=snapshot();total={}
    for r in reg['reservations']:total[r['endpoint']]=total.get(r['endpoint'],0)+r['slots']
    assert max(total.values(),default=0)<=4
    report=dict(passed=True,readback_at=reg['updated_at'],actor_calls=0,VM_calls=0,API_model_calls=0,groups=records,registry_capacity=total,
        e67d_future_flags_expected_not_claimed_runtime_until_config_written=True,old_e67d_high_costs_retained={'Q35':16844,'Q36':11490},
        high_and_low_protocols_not_modified=True,original_heldout_sources_or_labels_read=False,
        scope='Actual native-first owners and future generated configs; canary processes do not constitute model actor activity')
    p=ROOT/'artifacts/paired_native_first_admission_actual_readback_20261012.json';p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=str(p),passed=True,native_canary_groups=len(records),model_actor_calls=0)))
if __name__=='__main__':main()
