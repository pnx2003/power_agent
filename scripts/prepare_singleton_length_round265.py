"""CPU-only source freeze and all12 fixed checkpoints for a future diagnostic."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from power_agent.code_recipe_sampling_round157 import retained_mass
from power_agent.singleton_length_thought_round264 import SingletonLengthThoughtLLM

ROOT = Path('/cpfs01/pnx/power_agent')
ART = ROOT/'artifacts'
DEST = ART/'singleton_length_diagnostic_round265_20261017'
SOURCE = ART/'tb21_source_singleton_length_diagnostic_round265_20261017'
ARMS = ['singleton_length_thought_native', 'chunk_length_thought_control']


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    assert not (DEST/'protocol.json').exists(), 'Do not replace registered inputs or source'
    old = json.loads((ART/'length_thought_all_prefixes_round254_20261017/fixtures.json').read_text())['records']
    census = json.loads((ART/'code_singleton_run_readback_round262_20261017.json').read_text())
    lookup = {f"{r['study']}:{r['task']}:{r['request_serial']}":r for r in census['records'] if r['group'] != 'short_thought'}
    assert len(old) == len(lookup) == 12 and {r['key'] for r in old} == set(lookup)
    selected = {}
    for study in sorted({r['study'] for r in old}):
        manifest = json.loads((ART/f'tb21_manifest_{study}.json').read_text())
        for row in manifest['rows']:
            wanted = {r['request_serial'] for r in lookup.values() if r['study'] == study and r['task'] == row['task']}
            if row['arm'] != 'code_recipe' or not wanted:continue
            source = Path(row['outcome']).parent/'physical-rpc.jsonl'
            with source.open() as stream:
                for line in stream:
                    rpc = json.loads(line)
                    if rpc['serial'] not in wanted:continue
                    params = rpc['sampling_params']
                    assert all(params[k] == v for k, v in dict(temperature=.6, top_p=.95, top_k=20, presence_penalty=0.).items())
                    key = f"{study}:{row['task']}:{rpc['serial']}"
                    item = lookup[key]
                    trigger = item['first_1024_boundary_with_latest256_singleton']
                    boundary = min(trigger or 8192, 8192)
                    n = boundary-2
                    meta = rpc['usage'];raw = meta['output_token_logprobs'][:n]
                    tops = meta['output_top_logprobs'][:n]
                    trimmed = []
                    for top in tops:
                        mass, count = retained_mass(top)
                        part = top[:count+1]
                        assert retained_mass(part) == (mass, count)
                        trimmed.append(part)
                    selected[key] = dict(prior_code_meta=dict(output_token_logprobs=raw, output_top_logprobs=trimmed),
                        first_union_boundary=boundary, first_singleton_boundary=trigger,
                        checkpoint_tokens=n, original_rpc_file=str(source), original_request_serial=rpc['serial'])
                    wanted.remove(rpc['serial'])
                    if not wanted:break
    assert len(selected) == 12
    records = []
    for index, old_item in enumerate(old):
        item = selected[old_item['key']]
        n = item['checkpoint_tokens']
        prior = old_item['prior_reply_ids'][:n]
        assert prior == [int(r[1]) for r in item['prior_code_meta']['output_token_logprobs']]
        fixture = dict(key=old_item['key'], study=old_item['study'], task=old_item['task'],
            original_exhausted=old_item['original_exhausted'], input_prompt_ids=old_item['input_prompt_ids'],
            prior_reply_ids=prior, arm_order=ARMS if index % 2 == 0 else ARMS[::-1], **item)
        for enabled in [True, False]:
            model = object.__new__(SingletonLengthThoughtLLM)
            model.phase_think_end_id = 248069;model.stop_token_ids = [248044, 248046]
            model.early_singleton_enabled = enabled
            restored = model.prime_code_prefix(fixture['input_prompt_ids'],
                item['prior_code_meta']['output_token_logprobs'], item['prior_code_meta']['output_top_logprobs'])
            assert restored == prior
        records.append(fixture)
    (DEST/'fixtures.json').write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), records=records))+'\n')
    prior_source = ART/'tb21_source_qwen35_length_thought_screen_round255_20261017'
    assert (ROOT/'power_agent/prefix_length_thought_recipe_round252.py').read_bytes() == (prior_source/'power_agent/prefix_length_thought_recipe_round252.py').read_bytes()
    shutil.copytree(prior_source, SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    frozen = []
    for relative in ['power_agent/singleton_length_thought_round264.py', 'power_agent/singleton_length_audit_round264.py',
            'scripts/probe_singleton_length_round265.py', 'scripts/prepare_singleton_length_round265.py',
            'tests/test_singleton_length_thought_round264.py', 'tests/test_singleton_length_gate_round265.py']:
        path, target = ROOT/relative, SOURCE/relative
        target.parent.mkdir(parents=True, exist_ok=True);shutil.copyfile(path, target)
        assert path.read_bytes() == target.read_bytes()
        frozen.append(dict(path=str(path), snapshot=str(target)))
    protocol = dict(at=datetime.now(timezone.utc).isoformat(), arms=ARMS,
        population='All12 old206/215 Code replies still thinking at8192, fixed in254;9exhausted,3later closed.',
        source=str(SOURCE), fixtures=str(DEST/'fixtures.json'), frozen_files=frozen,
        proposal=dict(code=dict(temperature=.6, top_p=.95, top_k=20, presence_penalty=0.),
                      native=dict(temperature=1., top_p=1., top_k=-1, presence_penalty=0.),
                      thinking_chunk=1024, singleton_tail=256, length_fallback=8192,
                      natural_thought_close=True, code_actions=True, model_reply_cap=80000),
        control='Same1024 Code thinking chunks and8192 Native fallback; only early singleton disabled.',
        diagnostic_caps=dict(fresh_new_tokens=4096, checkpoint_new_tokens=2050, http_timeout_seconds=300),
        checkpoint='Two tokens before min(first singleton boundary,8192); all original input/prefix retained. '
                   'Actual same-forward support reconstructed, top telemetry only trimmed after the first outside support entry.',
        paths_per_endpoint=26, fresh_paths=2, saved_prefix_paths=24, alternate_paths_selected=0,
        no_task_or_environment_execution=True, task_gain_proven=False,
        registration_scope='Prospective new continuation diagnostic, exploratory historical population chosen after261/262/254; '
                           'not independent task confirmation or a formal64 registration.',
        admission='Only after all32 previous255 endpoint tasks actualdead, terminal, cleaned, originalresources and auditsTrue; '
                  'no eligible confirmation or unresolved-score review, endpoint registryempty, acquire one slot and total<=4.',
        new_model_calls_at_registration=0, new_environment_calls_at_registration=0,
        original_255_policy_unchanged=True, future_formal_task_admission=False)
    (DEST/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    print(json.dumps(dict(protocol=str(DEST/'protocol.json'), fixtures=len(records),
        checkpoints=[dict(key=r['key'], tokens=r['checkpoint_tokens'], first_union_boundary=r['first_union_boundary']) for r in records],
        frozen_files=len(frozen), new_model_calls=0, new_environment_calls=0)))


if __name__ == '__main__':main()
