"""Cache the exact native-built public training image via SDK OSS transport.

The reusable export/import functions run before actor startup. Standalone
watch mode is a best-effort export for already-live disposable probes: their
cleanup remains owned by the original probe and is never delayed or changed.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex

from dotenv import load_dotenv
from loguru import logger

ROOT = Path('/cpfs01/pnx/power_agent')
CACHE = ROOT / 'artifacts/tmax_native_training_image_cache_20261011'
PROXY_NAMES = ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy')


def utc():
    return datetime.now(timezone.utc).isoformat()


async def export_native_image(env, image, cache=CACHE):
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    name = image.rsplit(':', 1)[1]
    output = cache / (name + '.json')
    archive = cache / (name + '.tar.gz')
    partial = cache / (name + '.tar.gz.partial')
    report = dict(phase='preparing_export', started_at=utc(), image=image,
                  vm_session=env._session.session_id, archive=str(archive),
                  model_calls=0, hidden_tests_uploaded=False, source='Original native Dockerfile build')
    report.update(native_task_canary_passed=False, fixtures_present=False,
                  task_environment_ready=False)
    if getattr(env, 'native_original_prefix_stage', False):
        report.update(source='Exact original native common-base prefix plus unchanged original Dockerfile suffix via separately recorded transport recipe',
                      full_original_dockerfile_verbatim_built=False,
                      native_original_prefix_stage=getattr(env, 'build_report', {}).get('native_original_prefix_stage'))
    def save():
        output.write_text(json.dumps(report, indent=2) + '\n')
    save()
    try:
        prefix = await asyncio.to_thread(env._session.file_system.get_file_transfer_context_path)
        if not prefix:
            raise RuntimeError('SDK image transfer context unavailable')
        remote = prefix.rstrip('/') + '/tmax-native-' + name + '.tar.gz'
        command = 'set -o pipefail; sudo docker save ' + shlex.quote(image) + ' | gzip -1 > ' + shlex.quote(remote)
        result = await env._vm_exec('bash -c ' + shlex.quote(command), timeout_sec=1800)
        if result.return_code:
            raise RuntimeError('Native docker save failed: ' + (result.stderr or '')[-800:])
        size = await env._vm_exec('stat -c %s ' + shlex.quote(remote), timeout_sec=30)
        if size.return_code:
            raise RuntimeError('Export size unavailable')
        report.update(phase='downloading_original_native_archive', archive_bytes=int(size.stdout.strip()))
        save()
        env._session.file_system._ensure_file_transfer()._http_timeout = 600.
        transfer = await asyncio.to_thread(env._session.file_system.download_file, remote, str(partial),
                                          wait=True, wait_timeout=600., poll_interval=3.)
        if not transfer.success:
            raise RuntimeError('SDK native image download failed: ' + str(transfer.error_message))
        if partial.stat().st_size != report['archive_bytes']:
            raise RuntimeError('Native archive transfer size mismatch')
        partial.replace(archive)
        inventory = "python3 -m pip freeze; printf '\\nDPKG_PACKAGE_VERSIONS\\n'; dpkg-query -W -f='${Package}=${Version}\\n'"
        versions = await env._vm_exec('sudo docker run --rm --network none --entrypoint sh ' + shlex.quote(image) + ' -c ' + shlex.quote(inventory), timeout_sec=120)
        version_path = cache / (name + '.package_versions.txt')
        version_path.write_text((versions.stdout or '') + (versions.stderr or ''))
        report.update(phase='ready', ended_at=utc(), downloaded_bytes=transfer.bytes_received,
                      package_version_inventory=str(version_path), inventory_return_code=versions.return_code,
                      archive_import_not_yet_validated=True)
        save()
        return report
    except Exception as error:
        report.update(phase='export_error', ended_at=utc(), error=f'{type(error).__name__}: {error}')
        save()
        raise


async def import_native_image(env, image, record, allow_exported_failed_setup=False):
    """Load the saved original task image; do not rebuild/package-upgrade it."""
    usable_export = record['phase'] == 'ready' or (allow_exported_failed_setup and record['phase'] == 'exported_not_task_usable')
    if not usable_export or record['image'] != image:
        raise RuntimeError('Native cache record is not ready for this image')
    if not allow_exported_failed_setup and not record.get('task_environment_ready', False):
        raise RuntimeError('Native image storage completed but task canaries have not passed')
    if not allow_exported_failed_setup and not record.get('declared_public_python_dependencies_complete', True):
        raise RuntimeError('Original public setup has missing declared Python dependencies; preparation import only')
    archive = Path(record['archive'])
    if archive.stat().st_size != record['archive_bytes']:
        raise RuntimeError('Native cache archive size does not match saved export')
    prefix = await asyncio.to_thread(env._session.file_system.get_file_transfer_context_path)
    if not prefix:
        raise RuntimeError('SDK image transfer context unavailable')
    remote = prefix.rstrip('/') + '/tmax-cached-' + image.rsplit(':', 1)[1] + '.tar.gz'
    env._session.file_system._ensure_file_transfer()._http_timeout = 600.
    transfer = await asyncio.to_thread(env._session.file_system.upload_file, str(archive), remote,
                                      wait=True, wait_timeout=600., poll_interval=3.)
    if not transfer.success:
        raise RuntimeError('SDK native image cache upload failed: ' + str(transfer.error_message))
    loaded = await env._vm_exec('sudo docker load --input ' + shlex.quote(remote), timeout_sec=1800)
    if loaded.return_code or not await env._image_is_ready(image):
        raise RuntimeError('Native Docker cache import did not produce the expected image')
    return dict(image=image, original_archive=str(archive), uploaded_bytes=transfer.bytes_sent,
                load_return_code=loaded.return_code, native_import_validated=True,
                task_environment_ready=record.get('task_environment_ready', False))


async def watch(progress):
    # Import the native environment only after CLI credential setup; no task
    # tests, solutions, instructions, or actor constructors are used here.
    from agentbay import AgentBay
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from scripts.probe_tmax_training_environment import PublicDockerfileAgentBayEnvironment, TEMPLATE
    meta = json.loads(progress.read_text())
    environment_dir = Path(meta['environment_source'])
    task = Task(environment_dir.parent)
    config = json.loads(TEMPLATE.read_text())['environment']['kwargs'].copy()
    config['score_before_artifact_collection'] = False
    name = environment_dir.parent.name
    image = 'tmax-public-original:' + name
    paths = TrialPaths(progress.parent)
    env = PublicDockerfileAgentBayEnvironment(environment_dir=environment_dir,
        environment_name='tmax-export-only', session_id='tmax-export-only-' + name,
        trial_paths=paths, task_env_config=task.config.environment, **config)
    # This environment object only attaches to the known owned build VM. It
    # never calls start(), create_session(), stop(), or changes probe cleanup.
    env._session = (await asyncio.to_thread(AgentBay().get, meta['vm_session'])).session
    env._session.link_url = ''; env._session.token = ''
    while True:
        current = json.loads(progress.read_text())
        if current['phase'] == 'build_finished' and current['return_code']:
            raise RuntimeError('Original Dockerfile build is terminal with nonzero exit')
        if await env._image_is_ready(image):
            return await export_native_image(env, image)
        await asyncio.sleep(10)


async def main(paths):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in PROXY_NAMES:
        os.environ.pop(key, None)
    logger.remove(); logger.disable('agentbay')
    results = await asyncio.gather(*(watch(path) for path in paths), return_exceptions=True)
    for path, result in zip(paths, results):
        print(json.dumps(dict(progress=str(path), result=result if not isinstance(result, Exception)
                              else f'{type(result).__name__}: {result}')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--progress', action='append', required=True)
    args = parser.parse_args()
    asyncio.run(main([Path(path) for path in args.progress]))
