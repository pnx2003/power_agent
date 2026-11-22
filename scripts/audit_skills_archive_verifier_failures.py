"""Separate terminal transport failures, invalid grading, and public actor evidence."""
from collections import Counter
from datetime import datetime,timezone
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile
from scripts.run_tb21_v79_sampling import ROOT,alive

OUTPUT=ROOT/'artifacts/skills_archive_verifier_failures_audit_20261011.json'


def main():
    m=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    rows=[];active=[];archived=[]
    for c in m['cells']:
        live=alive(c.get('pid'))
        agent_paths=list(Path(c['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
        if live:active.append(dict(task=c['task'],host=c['host'],pid=c['pid'],actor_event_file_exists=bool(agent_paths),transport=c.get('preparation_transport')))
        for previous in c.get('previous_verifier_integration_attempts',[]):
            archived.append(dict(task=c['task'],result_path=previous['result_path'],raw_reported_verifier=previous['raw_reported_verifier'],actor_usage=previous['actor_usage'],attempt_kind=previous['attempt_kind']))
        for path in Path(c['job']).glob('*/result.json'):
            result=json.loads(path.read_text());exception=result.get('exception_info') or {}
            stdout=path.parent/'verifier/test-stdout.txt';text=stdout.read_text(errors='replace') if stdout.exists() else ''
            invalid_lines=[line for line in text.splitlines() if '/verifier/' in line and ('file or directory not found' in line or "can't open file" in line or 'No such file or directory' in line)]
            rows.append(dict(task=c['task'],host=c['host'],original_result=str(path),original_reported_verifier=result.get('verifier_result'),agent_execution=result.get('agent_execution'),actor_usage={k:(result.get('agent_result') or {}).get(k) for k in ['n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd']},exception_type=exception.get('exception_type'),grading_integration_invalid=bool(invalid_lines),grading_evidence=invalid_lines,stdout_path=str(stdout),retained_verifier_files=[dict(name=f.name,bytes=f.stat().st_size) for f in (path.parent/'verifier').iterdir() if f.is_file() and f.name not in ['reward.txt','reward.json','ctrf.json','test-stdout.txt','test-stderr.txt']] if (path.parent/'verifier').exists() else []))
    task='exceltable-in-ppt';cell=next(c for c in m['cells'] if c['task']==task)
    result_path=next(Path(cell['job']).glob('*/result.json'))
    original=ROOT/'artifacts/v83_skillsbench_tasks_20261011'/task/'environment/input.pptx'
    generated=result_path.parent/'verifier/results.pptx'
    embedding='ppt/embeddings/Microsoft_Excel_Worksheet.xlsx'
    with zipfile.ZipFile(original) as before,zipfile.ZipFile(generated) as after:
        changes=[name for name in before.namelist() if name in after.namelist() and before.read(name)!=after.read(name)]
        def semantic_xml(data):
            def tree(element):
                text=element.text or ''
                if not text.strip() and not element.tag.endswith('}t'):text=''
                tail=element.tail or ''
                if not tail.strip():tail=''
                return (element.tag,sorted(element.attrib.items()),text,tail,[tree(child) for child in element])
            return tree(ET.fromstring(data))
        non_embedding_changes=[name for name in changes if name!=embedding]
        semantic_changes=[name for name in non_embedding_changes if semantic_xml(before.read(name))!=semantic_xml(after.read(name))]
        ppt=dict(output_preserved=True,original_input=str(original),generated_output=str(generated),entry_names_identical=set(before.namelist())==set(after.namelist()),changed_entries=changes,non_embedding_byte_changes=len(non_embedding_changes),non_embedding_xml_semantic_changes=semantic_changes)
        with zipfile.ZipFile(io.BytesIO(before.read(embedding))) as old,zipfile.ZipFile(io.BytesIO(after.read(embedding))) as new:
            changed=[name for name in old.namelist() if name in new.namelist() and old.read(name)!=new.read(name)]
            ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            def cells(z):
                sheet=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
                return {c.get('r'):dict(formula=c.findtext('m:f',namespaces=ns),value=c.findtext('m:v',namespaces=ns)) for c in sheet.findall('.//m:c',ns)}
            old_cells=cells(old);new_cells=cells(new)
            ppt.update(changed_excel_entries=changed,changed_cells={name:dict(before=old_cells.get(name),after=value) for name,value in new_cells.items() if old_cells.get(name)!=value},original_formula_count=sum(v['formula'] is not None for v in old_cells.values()),formula_text_preserved=all(new_cells.get(name,{}).get('formula')==v['formula'] for name,v in old_cells.items() if v['formula'] is not None))
    trajectory=json.loads((result_path.parent/'agent/trajectory.json').read_text())
    public_steps=[dict(step_id=s.get('step_id'),timestamp=s.get('timestamp'),message=s.get('message')) for s in trajectory['steps'] if s.get('source')=='agent']
    refills=[c['task'] for c in m['cells'] if c.get('archive_preagent_refill')]
    hosts=[145,152,148,153,157,161]
    concurrency={str(host):dict(live_skill_trials=sum(c['host']==host for c in active),live_actor_event_files=sum(c['host']==host and c['actor_event_file_exists'] for c in active),limit=4) for host in hosts}
    out=dict(at=datetime.now(timezone.utc).isoformat(),original_task_count=len(m['cells']),scheduler_pid=m.get('scheduler_pid'),scheduler_alive=alive(m.get('scheduler_pid'),b'scripts.run_v83_skillsbench'),current_states=dict(Counter(c['status'] for c in m['cells'])),current_results=rows,archived_verifier_integration_attempts=archived,current_reported_scored=sum(r['original_reported_verifier'] is not None for r in rows),current_invalid_grading=sum(r['grading_integration_invalid'] for r in rows),actor_reruns_performed_by_audit=0,original_rewards_modified=False,live_jobs_mutated=False,active=active,concurrency=concurrency,skills_concurrency_limits_met=all(v['live_skill_trials']<=v['limit'] for v in concurrency.values()),bounded_archive_refill_tasks=refills,bounded_archive_refills_unique=len(refills)==len(set(refills)),exceltable_public_actor_artifact=ppt,exceltable_public_actor_steps=public_steps,exceltable_failure_interpretation='Original reward zero resulted from a missing official /verifier/test_outputs.py path; no official test ran. Generated workbook changes only the intended worksheet cell and preserves formulas; PPT XML serialization differences are recorded separately. Pending an independent full official verifier rerun; no actor rerun or change to original reward.')
    native_path=ROOT/'artifacts/skills_verifier_path_native_20261011.json'
    if native_path.exists():
        native=json.loads(native_path.read_text())
        out['exceltable_independent_native_correction']={k:native.get(k) for k in ['phase','mapping_native_passed','corrected_verifier_result','test_summary','actor_rerun','original_result_modified']}
        if native.get('mapping_native_passed'):
            out['exceltable_failure_interpretation']='Original reward zero came from missing /verifier/test_outputs.py. Fresh original VM and unmodified complete official Harbor verifier on retained actor output collected and passed all 8 tests, independently returning reward1. Original reward and actor costs are retained, and actor was not rerun.'
    from scripts.watch_skills_mapped_official_scores import observe
    mapped=observe()
    out['mapped_actual_official_scores']={k:mapped[k] for k in ['completed_mapped_scores','valid_official_score_tasks','valid_official_passes']}
    offline_native=ROOT/'artifacts/skills_offline_package_native_20261011.json'
    if offline_native.exists():out['offline_provider_package_native_control']=json.loads(offline_native.read_text())
    OUTPUT.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['at','original_task_count','current_reported_scored','current_invalid_grading','concurrency','skills_concurrency_limits_met','bounded_archive_refills_unique','exceltable_public_actor_artifact']}))


if __name__=='__main__':main()
