"""Read existing development collections; no tokenizer, fit, model or API."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts.read_first_paid_head_feedback import read_first_paid_head_feedback
from scripts.tmax_K1_source_public_renderer import native_sections

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT/'artifacts/independent_teacher_current_replay_inventory_round30_20261012'


def lines(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def midpoint_first_turn(trial, collection, role):
    branch = trial if role == 0 else trial/'secondary'
    response = collection['head_records'][str(role)]['response']
    assert response['extra']['generation_status'] == 'complete'
    events = lines(branch/'agent/cumulative_mcmc_events.jsonl')
    samples = [e for e in events if e.get('event') == 'sample']
    matches = [e for e in samples if e.get('response') == response['content']
               and e.get('completion_token_ids') == response['completion_token_ids']]
    assert len(matches) == 1 and matches[0] == samples[0]
    event = matches[0]
    assert event['sample_id'] == 1 and not event.get('action_interrupted', False)
    if role == 0:
        source = branch/'agent/trajectory.json'
        steps = [s for s in json.loads(source.read_text())['steps']
                 if s.get('source') == 'agent'
                 and (s.get('metrics') or {}).get('completion_token_ids')
                 == response['completion_token_ids']]
        assert len(steps) == 1
        step = steps[0]
        assert [x['content'] for x in step.get('observation', {}).get('results', [])] == [event['observation']]
        commands = []
        for call in step.get('tool_calls') or []:
            assert call['function_name'] == 'bash_command'
            args = call['arguments']
            commands.append(dict(keystrokes=args['keystrokes'], duration_sec=args['duration']))
    else:
        source = branch/'public-history.json'
        first = json.loads(source.read_text())[0]
        assert first['response']['content'] == response['content']
        assert first['response']['completion_token_ids'] == response['completion_token_ids']
        assert first['observation'] == event['observation'] and first['sample_id'] == 1
        commands = first['commands']
    turn = dict(commands=commands, observation=event['observation'],
                pending_completion_after=event['pending_completion_after'],
                terminal=event['terminal'], timeout_occurred=event['timeout_occurred'])
    return response, turn, str(source), event['timestamp']


def main():
    if (OUT/'manifest.json').exists():
        raise RuntimeError('Independent inventory already exists; no repeated readout')
    rows, pair_records = [], []
    pair_labels = {x['feature_id']: x for x in lines(ROOT/'artifacts/paired_selection_training_20261012/labels.jsonl')}
    for pair in lines(ROOT/'artifacts/paired_selection_training_20261012/features.jsonl'):
        label = pair_labels[pair['feature_id']]
        pair_id = 'pi_H/'+pair['feature_id']
        actual_labels = [label['primary_official_reward'], label['secondary_official_reward']]
        pair_records.append(dict(pair_id=pair_id, task=pair['task'], model=pair['model'],
                                 family='pi_H', resource_stratum=pair['resource_stratum'],
                                 labels=actual_labels, valid_pair_labels=True,
                                 contrast=actual_labels[0] != actual_labels[1]))
        for role in (0, 1):
            entry = dict(pair_id=pair_id, role=role, family='pi_H', task=pair['task'],
                         model=pair['model'], resource_stratum=pair['resource_stratum'],
                         source_directory=pair['source_directory'], label=actual_labels[role])
            try:
                feedback = read_first_paid_head_feedback(pair, role)
                response = pair['heads'][role]['raw_response']
                turn = feedback['public_first_turn']
                assert not ('Test execution complete.' in turn['observation'] and 'Reward:' in turn['observation'])
                entry.update(status='public_K1_extracted', sections=native_sections(
                    pair['task_instruction'], response, turn, dict(commands=turn['commands'])),
                    source_event_file=feedback['source_event_file'],
                    source_tool_records=feedback['executed_commands_source'],
                    resources=feedback['resources'], target_policy=feedback['target_scope'])
            except (AssertionError, KeyError, ValueError, FileNotFoundError) as error:
                entry.update(status='public_K1_unavailable', reason=type(error).__name__+': '+str(error))
            rows.append(entry)
    c19 = json.loads((ROOT/'artifacts/paired_midpoint_first_c19_endpoint_refill1_actual_readback_round25_20261012.json').read_text())['roles']
    remaining = json.loads((ROOT/'artifacts/paired_midpoint_fixed8_continuation_actual_readback_round26_20261012.json').read_text())['rows']
    for receipt in c19+remaining:
        trial = Path(receipt['trial']); collection = json.loads((trial/'collection.json').read_text())
        task = receipt.get('task', 'task_000000_c19dda5b')
        model = 'Qwen/Qwen3.5-35B-A3B' if receipt['role'] == 'Q35' else 'Qwen/Qwen3.6-35B-A3B'
        pair_id = 'pi_M/'+task+'/'+receipt['role']
        valid = collection['midpoint_pair_validity']['valid'] is True
        labels = collection['midpoint_supervised_labels'] if valid else [None, None]
        assert labels == receipt['supervised_labels']
        pair_records.append(dict(pair_id=pair_id, task=task, model=model, family='pi_M',
                                 resource_stratum='L8192_piM_K4', labels=labels,
                                 valid_pair_labels=valid, contrast=valid and labels[0] != labels[1],
                                 midpoint_missing_reason=collection.get('midpoint_missing_reason'),
                                 bMid=collection.get('midpoint_common_remaining_tokens')))
        instruction = (ROOT/'data/tmax_executable_cohort16_tasks_20261011'/task/'instruction.md').read_text()
        for role in (0, 1):
            entry = dict(pair_id=pair_id, role=role, family='pi_M', task=task, model=model,
                         resource_stratum='L8192_piM_K4', source_directory=str(trial),
                         label=labels[role], label_valid_for_recorded_midpoint_law=valid)
            try:
                response, turn, source, timestamp = midpoint_first_turn(trial, collection, role)
                assert not ('Test execution complete.' in turn['observation'] and 'Reward:' in turn['observation'])
                entry.update(status='public_K1_extracted', sections=native_sections(
                    instruction, response, turn, dict(commands=turn['commands'])),
                    source_event_file=str((trial if role == 0 else trial/'secondary')/'agent/cumulative_mcmc_events.jsonl'),
                    source_tool_records=source,
                    resources=dict(original_total_limit=collection['original_token_limit'],
                                   initial_head_costs=[collection['head_records'][str(i)]['cost'] for i in (0,1)],
                                   common_K1_tokens=collection['common_remaining_tokens'],
                                   bMid=collection.get('midpoint_common_remaining_tokens'),
                                   exact_K1_remaining_seconds=None,
                                   original_absolute_deadline=collection['common_absolute_deadline'],
                                   first_post_tool_timestamp=timestamp),
                    target_policy='Recorded pi_M bridge from K1 to K4, capped floor(b0/2) per branch; native pause/wait for both, common bMid=b0-d0-d1 guide tails, inherited deadline; serial official grading after both stop. Validity conditions on reached positive-budget K4 commit.')
            except (AssertionError, KeyError, ValueError, FileNotFoundError) as error:
                entry.update(status='public_K1_unavailable', reason=type(error).__name__+': '+str(error))
            rows.append(entry)
    public = [{k:v for k,v in r.items() if k != 'label'} for r in rows]
    (OUT/'public_K1_sections.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in public))
    (OUT/'labels_separate.jsonl').write_text(''.join(json.dumps(dict(pair_id=r['pair_id'],role=r['role'],label=r['label']))+'\n' for r in rows))
    summaries = []
    for family, stratum, model in sorted({(p['family'],p['resource_stratum'],p['model']) for p in pair_records}):
        ps = [p for p in pair_records if (p['family'],p['resource_stratum'],p['model']) == (family,stratum,model)]
        rs = [r for r in rows if (r['family'],r['resource_stratum'],r['model']) == (family,stratum,model)]
        available = {r['pair_id'] for r in rs if r['status']=='public_K1_extracted'}
        contrasts = [p for p in ps if p['contrast'] and all(
            r['status']=='public_K1_extracted' for r in rs if r['pair_id']==p['pair_id'])]
        summaries.append(dict(family=family,resource_stratum=stratum,model=model,
                              planned_pairs=8, archived_pairs=len(ps), K1_rows=len(rs),
                              K1_available=sum(r['status']=='public_K1_extracted' for r in rs),
                              K1_unavailable=sum(r['status']!='public_K1_extracted' for r in rs),
                              valid_label_pairs=sum(p['valid_pair_labels'] for p in ps),
                              missing_label_pairs=8-sum(p['valid_pair_labels'] for p in ps),
                              contrast_pairs_ready_for_future_score=len(contrasts),
                              contrast_tasks=[p['task'] for p in contrasts],
                              no_contrast_pair_labels=[p['pair_id'] for p in ps if p['valid_pair_labels'] and not p['contrast']]))
    manifest = dict(at=datetime.now(timezone.utc).isoformat(), labels_already_seen=True,
                    independent_confirmation=False, source_theta_received=False,
                    scored_now=False, encoder_calls=0,fit_calls=0,API_calls=0,VM_calls=0,
                    new_expanded_teacher_labels_read=False, summaries=summaries, pairs=pair_records,
                    total_K1_rows=len(rows), total_public_K1_available=sum(r['status']=='public_K1_extracted' for r in rows),
                    null_label_rows=sum(r['label'] is None for r in rows),
                    future_scoring='After source theta is frozen, encode these exact native sections with identical source renderer/token caps; no calibration, sign flip, fit or score-dependent subset. First scorer use needs source checkpoint provenance. Different cached K1 renderer embeddings cannot substitute.',
                    scope='Exploratory teacher-to-current outcome ranking falsification on previously observed development pairs. Separate pi_H/pi_M, model and budget strata. No new K1 fixed-remaining-budget mu, independent confirmation, optimal value or fair online gain.',
                    availability= dict(Counter(r['status'] for r in rows)),
                    artifact_paths=dict(public_features=str(OUT/'public_K1_sections.jsonl'),labels=str(OUT/'labels_separate.jsonl')))
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(total_rows=manifest['total_K1_rows'],available=manifest['total_public_K1_available'],null_labels=manifest['null_label_rows'],summaries=summaries),ensure_ascii=False))


if __name__ == '__main__':
    main()
