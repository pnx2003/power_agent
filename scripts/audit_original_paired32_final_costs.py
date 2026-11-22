"""Read the finalized original32; preserve invalid labels and billed resources."""
import json
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
OUTPUT=ROOT/'artifacts/original_paired32_final_costs_round25_20261012.json'
def total(rows,key):
    values=[r[key]for r in rows];known=[v for v in values if isinstance(v,(int,float))]
    return dict(total=sum(known) if len(known)==len(values) else None,known_subtotal=sum(known),known_pairs=len(known),unknown_pairs=len(values)-len(known))
def main():
    manifest=json.loads((ROOT/'artifacts/paired_selection_training_manifest_20261012.json').read_text());rows=[]
    for r in manifest['rows']:
        directory=Path(r['directory']);c=json.loads((directory/'collection.json').read_text())
        primary=c.get('primary_all_rpc_usage')or{};secondary=c.get('secondary_suffix_usage')or{}
        def summed(a,b):return a+b if isinstance(a,(int,float))and isinstance(b,(int,float))else None
        row=dict(stratum=r['stratum'],model=r['model'],task=r['task'],group=r['group'],directory=str(directory),valid_label_pair=r.get('features_exported')is True,
            final_collection_status=c.get('status'),primary_returned_tokens=c.get('primary_final_tokens'),secondary_returned_tokens=c.get('secondary_used_tokens'),
            aggregate_returned_tokens=c.get('aggregate_returned_tokens'),
            input_tokens=summed(primary.get('n_input_tokens'),secondary.get('prompt_tokens')),
            cache_tokens=summed(primary.get('n_cache_tokens'),secondary.get('cache_tokens')),
            primary_usage=primary,secondary_usage=secondary,
            monetary_cost_known=False,VM_cost_known=False,
            raw_rewards=[(c.get(k)or{}).get('rewards',{}).get('reward')for k in ('primary_verifier_result','secondary_verifier_result')])
        if row['aggregate_returned_tokens'] is not None:assert row['aggregate_returned_tokens']==row['primary_returned_tokens']+row['secondary_returned_tokens']-c['prefix_used_tokens']
        rows.append(row)
    summaries=[]
    for stratum in ('L131072','L8192'):
        for model in ('Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.5-35B-A3B'):
            group=[r for r in rows if r['stratum']==stratum and r['model']==model]
            summaries.append(dict(stratum=stratum,model=model,planned_pairs=8,finalized_pairs=len(group),valid_label_pairs=sum(r['valid_label_pair']for r in group),invalid_tasks=[r['task']for r in group if not r['valid_label_pair']],
                output_returned_tokens=total(group,'aggregate_returned_tokens'),input_tokens=total(group,'input_tokens'),cache_tokens=total(group,'cache_tokens')))
    report=dict(at=datetime.now(timezone.utc).isoformat(),source_manifest=str(ROOT/'artifacts/paired_selection_training_manifest_20261012.json'),
        all32_finalized=len(rows)==32 and all(r['final_collection_status'].startswith('completed_')for r in rows),valid_pair_count=sum(r['valid_label_pair']for r in rows),rows=rows,summaries=summaries,
        overall={key:total(rows,key)for key in ('aggregate_returned_tokens','input_tokens','cache_tokens')},
        invalid_costs_retained=True,all_initial_capture_zero=True,guide_compiler_and_VM_preparation_costs_not_included_or_zeroed=True,
        monetary_cost_and_VM_cost_unknown=True,monetary_reported_zero_is_not_billing_evidence=True,
        frozen12_frozen10_frozen27_unchanged=True,new_actor_calls=0,SDK_calls=0)
    OUTPUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(output=str(OUTPUT),all32_finalized=report['all32_finalized'],valid_pairs=report['valid_pair_count'],overall=report['overall'])))
if __name__=='__main__':main()
