"""Retain only the original shared Dockerfile base prefix from an exact archive.

No filesystem layer is rewritten and no task post-install layer is retained.
Docker computes its own protocol image identifiers at import; this script does
not compute file digests. The prefix remains preparation-only until task build
cache hits and all task-specific native canaries have actually passed.
"""
import copy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tarfile

ROOT = Path('/cpfs01/pnx/power_agent')
SOURCE = ROOT / 'artifacts/tmax_native_training_image_cache_20261011/task_000000_c19dda5b.tar.gz'
DEST = ROOT / 'artifacts/tmax_original_common_base_prefix_cache_20261011'
IMAGE = 'tmax-public-common-base:public20261011'


def main():
    DEST.mkdir(exist_ok=True)
    archive = DEST / 'public20261011.tar.gz'
    with tarfile.open(SOURCE, 'r:gz') as original:
        manifests = json.load(original.extractfile('manifest.json'))
        assert len(manifests) == 1
        manifest = manifests[0]
        config = json.load(original.extractfile(manifest['Config']))
        end = next(i for i, entry in enumerate(config['history'])
                   if entry.get('created_by') == '/bin/sh -c bash /tmp/base_install.sh && rm /tmp/base_install.sh')
        history = config['history'][:end + 1]
        layer_count = sum(not entry.get('empty_layer', False) for entry in history)
        assert layer_count == 3 and len(manifest['Layers']) == 6
        layers = manifest['Layers'][:layer_count]
        roots = {entry.split('/', 1)[0] for entry in layers}
        derived = copy.deepcopy(config)
        derived['history'] = history
        derived['rootfs']['diff_ids'] = derived['rootfs']['diff_ids'][:layer_count]
        derived['created'] = history[-1]['created']
        for key in ['container', 'parent']:
            derived.pop(key, None)
        if 'container_config' in derived:
            derived['container_config']['Cmd'] = ['/bin/sh', '-c', 'bash /tmp/base_install.sh && rm /tmp/base_install.sh']
            derived['container_config']['Image'] = ''
        config_name = 'common-base-prefix-config.json'
        output_manifest = [dict(Config=config_name, RepoTags=[IMAGE], Layers=layers)]
        copied = []
        with tarfile.open(archive, 'w:gz', compresslevel=1) as target:
            for member in original:
                if member.name.split('/', 1)[0] in roots:
                    target.addfile(member, original.extractfile(member) if member.isfile() else None)
                    copied.append(dict(name=member.name, bytes=member.size))
            for name, value in [(config_name, derived), ('manifest.json', output_manifest)]:
                payload = json.dumps(value).encode()
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                target.addfile(member, io.BytesIO(payload))
    record = dict(phase='exported_not_task_usable', image=IMAGE, archive=str(archive),
        archive_bytes=archive.stat().st_size, source=str(SOURCE),
        scope='Original public common base prefix only; no task fixtures',
        extraction='Exact first three original Docker save layer members; original history through shared base_install RUN only',
        source_history_entries_retained=len(history), source_layers_retained=layer_count,
        source_layers_excluded=3, original_filesystem_layer_bytes_rewritten=False,
        original_base_script='data/tmax_executable_training_tasks_20261011/task_000000_c19dda5b/environment/base_install.sh',
        native_task_canary_passed=False, task_environment_ready=False, fixtures_present=False,
        native_dependency_repair_still_required=True, builder_cache_hit_not_yet_verified=True,
        model_calls=0, hidden_tests_read=False, created_at=datetime.now(timezone.utc).isoformat(),
        copied_original_members=copied)
    output = DEST / 'public20261011.json'
    output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({key: record[key] for key in ['phase', 'archive', 'archive_bytes', 'source_layers_retained', 'source_layers_excluded']}))


if __name__ == '__main__':
    main()
