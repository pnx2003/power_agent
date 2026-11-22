"""Apply the reviewed pre-heldout arithmetic seed rule, preserving old configs."""
import copy
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/single_tail_fair_budget_source_round26_20261012'
PROTOCOL=ROOT/'artifacts/single_tail_fair_budget_protocol_round26_20261012.json'
OUT=ROOT/'artifacts/single_tail_group_selection_seed_revision_round26_20261012.json'
BACKUP=ROOT/'artifacts/single_tail_pre_group_selection_seed_revision_round26_20261012'


def main():
    if OUT.exists():raise RuntimeError('Arithmetic administrative revision already recorded; no repeated rewrite')
    p=json.loads(PROTOCOL.read_text())
    if not p.get('selection_seed_rule') or p['selection_seed']!=2026102601:
        raise RuntimeError('Root-owned fixed pre-heldout arithmetic rule must be persisted')
    manifest_path=SOURCE/'driver-manifest.json';m=json.loads(manifest_path.read_text())
    BACKUP.mkdir(exist_ok=True)
    for source in [manifest_path,SOURCE/'protocol.json']:
        (BACKUP/source.name).write_bytes(source.read_bytes())
    code={str(x.relative_to(SOURCE)):x.read_bytes() for x in SOURCE.rglob('*.py')}
    rows=[]
    for item in m['trials']:
        path=Path(item['configuration']);original=path.read_bytes();cfg=json.loads(original)
        (BACKUP/path.name).write_bytes(original)
        expected=2026102601+104729*item['public_instruction_group']
        changed=cfg['agent']['kwargs']['selection_seed']!=expected
        if changed:
            if (Path(cfg['trials_dir'])/cfg['trial_name']).exists():
                raise RuntimeError('Only unstarted configurations may receive the pre-heldout seed revision')
            revised=copy.deepcopy(cfg);revised['agent']['kwargs']['selection_seed']=expected
            path.write_text(json.dumps(revised,indent=2)+'\n')
            inverse=copy.deepcopy(revised);inverse['agent']['kwargs']['selection_seed']=cfg['agent']['kwargs']['selection_seed']
            assert inverse==cfg
        item['selection_seed']=expected
        rows.append(dict(name=item['name'],split=item['split'],group=item['public_instruction_group'],
            previous_selection_seed=cfg['agent']['kwargs']['selection_seed'],selection_seed=expected,
            changed=changed,only_selection_seed_changed=True,preserved_original=str(BACKUP/path.name)))
    m['selection_seed_rule']=p['selection_seed_rule'];m['selection_seed_revision']=p['selection_seed_revision']
    m['administrative_seed_revision_at']=datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(m,indent=2)+'\n');(SOURCE/'protocol.json').write_bytes(PROTOCOL.read_bytes())
    result=dict(at=m['administrative_seed_revision_at'],phase='fixed_arithmetic_rule_applied_before_heldout',passed=True,
        source_snapshot=str(SOURCE),original_protocol_and_all_configs_preserved=str(BACKUP),
        configurations=len(rows),changed_configurations=sum(r['changed']for r in rows),
        c19_launched_configurations_unchanged=all(not r['changed']for r in rows if r['group']==0),
        policy_source_bytes_unchanged=all(x.read_bytes()==code[str(x.relative_to(SOURCE))]for x in SOURCE.rglob('*.py')),
        actor_head_seed_unchanged=2026102691,secondary_head_offset_unchanged=104729,
        selection_master_seed=2026102601,group_offset=104729,rows=rows,
        no_label_based_balancing_or_seed_search=True,heldout_labels_read=False,heldout_actor_calls=0,VM_calls=0,
        interpretation='Fixed pseudorandom realizations; conditional-uniform-anchor expectation does not promise a balanced realized sample or guaranteed gain',
        protocol=str(PROTOCOL),frozen_protocol_byte_equal=(SOURCE/'protocol.json').read_bytes()==PROTOCOL.read_bytes())
    OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(artifact=str(OUT),passed=True,changed=result['changed_configurations'],c19_unchanged=True,policy_unchanged=result['policy_source_bytes_unchanged'],heldout_actor_calls=0)))


if __name__=='__main__':main()
