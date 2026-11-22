"""Prepare a separate frozen CPU-readable revision; never load model weights."""
import difflib
import json
from pathlib import Path
import shutil

from scripts.review_same_context_headers_round32 import inspect_weights

ROOT = Path('/cpfs01/pnx/power_agent')
OLD = ROOT / 'artifacts/rl_published_pair_token_diagnostic_round32_20261012'
NEW = ROOT / 'artifacts/rl_published_pair_token_diagnostic_dtype_readback_round32_20261012'


def main():
    if NEW.exists(): raise RuntimeError('Keep this prepared revision immutable')
    headers = inspect_weights()
    names = [r['tensor'] for r in headers['language_dtype_differences'] if r['initial'] == 'F32']
    assert len(names) == 48
    NEW.mkdir()
    for name in ('exact_public_token_inputs.jsonl', 'panel_registration.json'):
        shutil.copyfile(OLD / name, NEW / name)
        assert (OLD / name).read_bytes() == (NEW / name).read_bytes()
    shutil.copytree(OLD / 'frozen_source', NEW / 'frozen_source')
    path = NEW / 'frozen_source/scripts/run_same_context_token_density_round32.py'
    before = path.read_text()
    after = before.replace("ROOT/'artifacts/rl_published_pair_token_diagnostic_round32_20261012/manifest.json'",
                           "ROOT/'artifacts/rl_published_pair_token_diagnostic_dtype_readback_round32_20261012/manifest.json'")
    after = after.replace('initial48 exported F32 A_log/norm tensors cast, not historical precision',
                          'actual parameter dtype readback pending; requested dtype is not historical precision')
    anchor = "    body=model.model.language_model.to('cuda:0').eval()\n"
    block = '''    # Read metadata of the actually loaded parameters before scoring.
    # Requested BF16 does not by itself prove each F32-exported tensor cast.
    from collections import Counter
    parameters=dict(model.named_parameters())
    language={name:parameter for name,parameter in parameters.items()
        if name.startswith('model.language_model.') or name=='lm_head.weight'}
    exported_F32=[]
    for name in manifest['initial_exported_F32_language_tensor_names']:
        parameter=parameters.get(name)
        if parameter is None:
            raise RuntimeError('Loaded language parameter absent from dtype readback: '+name)
        exported_F32.append(dict(name=name,published_initial_export_dtype='F32',
            published_RL500_export_dtype='BF16',actual_loaded_dtype=str(parameter.dtype),
            shape=list(parameter.shape),device=str(parameter.device)))
    report.update(actual_language_and_head_parameter_count=len(language),
        actual_language_and_head_dtype_counts=dict(Counter(str(p.dtype)for p in language.values())),
        actual_all_model_parameter_dtype_counts=dict(Counter(str(p.dtype)for p in parameters.values())),
        actual_initial_exported_F32_language_parameters=exported_F32,
        actual_model_keep_in_fp32_modules=sorted(model._keep_in_fp32_modules or []),
        actual_model_keep_in_fp32_modules_strict=sorted(model._keep_in_fp32_modules_strict or []),
        actual_dtype_readback_before_forward=True,historical_precision_reproduced=False)
    save()
'''
    assert before.count(anchor) == 1
    after = after.replace(anchor, block + anchor)
    path.write_text(after)
    (NEW / 'runner_only_source_diff.txt').write_text(''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
        fromfile='original_frozen_runner', tofile='new_dtype_readback_frozen_runner')))
    manifest = json.loads((OLD / 'manifest.json').read_text())
    manifest.update(source_snapshot=str(NEW / 'frozen_source'), public_inputs=str(NEW / 'exact_public_token_inputs.jsonl'),
        registration=str(NEW / 'panel_registration.json'), output_prefix=str(NEW / 'conditional_density'),
        initial_exported_F32_language_tensor_names=names,
        dtype_readback_revision_parent=str(OLD / 'manifest.json'),
        dtype_revision_scope='Only actual loaded parameter dtype counts/48-name table and keep-FP32 flags; no model/proposal/scoring numerical-law change.')
    manifest['scorer_contract']['forward_dtype'] = 'Common requested bfloat16; all actual parameter dtypes and initial48 exported F32 language tensors read back after loading, before forward.'
    for command in manifest['prospective_launch_commands']:
        command['cwd'] = str(NEW / 'frozen_source')
        argv = command['argv']; argv[argv.index('--manifest') + 1] = str(NEW / 'manifest.json')
        command['launch_authorized'] = False
    (NEW / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    proof = dict(prepared_no_load=True, parent=str(OLD), namespace=str(NEW), input_and_registration_byte_equal=True,
        only_runner_source_changed=True, exported_initial_F32_language_names=len(names), actual_dtype_readback_pending=True,
        model_weights_GPU_API_VM_calls=0)
    (NEW / 'prelaunch_dtype_revision_receipt.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof))


if __name__ == '__main__': main()
