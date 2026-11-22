"""Build unmodified public TMax environments on disposable AgentBay VMs.

Only environment/ is uploaded. This probe never reads or uploads tests/,
solutions, or reward files and never invokes a language model.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import tarfile
import time

from dotenv import load_dotenv
from loguru import logger
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from power_agent.rotating_mirror_environment import RefillAgentBayEnvironment

ROOT = Path('/cpfs01/pnx/power_agent')
TASK_ROOT = ROOT / 'data/tmax_executable_training_tasks_20261011'
TEMPLATE = ROOT / 'artifacts/research-v8b-guide-vulnerable-secret-seed2026108800-remote148-20261011.json'
MANIFEST = ROOT / 'artifacts/tmax_training_environment_probe_20261011.json'
PROXY_NAMES = ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY')
RUN_OVERRIDES = {}
COMMON_BASE_TASKS = {'task_000000_c19dda5b', 'task_000001_e67d5628', 'task_000002_8be5378a', 'task_000003_2a1af405',
                     'task_000004_b4949f3f', 'task_000005_162ed362', 'task_000006_74a36316', 'task_000007_eadb8636'}
FIXTURE_COMMANDS = {
    'task_000000_c19dda5b': 'test -s /app/fixtures/image.png && test -s /app/bug_report.png && test -x /app/oracle_parser && test -d /home/user/telemetry_repo/.git && printf "fixture_files_present\\n" && git -c safe.directory=/home/user/telemetry_repo -C /home/user/telemetry_repo rev-list --count HEAD',
    'task_000000_f8baca82': 'test -s /home/user/network_data.csv && printf "fixture_csv_present\\n" && wc -l /home/user/network_data.csv',
    'task_000001_1a03ebc5': 'test -s /home/user/data.csv && test -s /home/user/plot.py && printf "fixture_csv_present\\n" && wc -l /home/user/data.csv',
    'task_000001_e67d5628': 'test -s /app/fixtures/minicalc/minicalc.c && test -s /app/fixtures/minicalc/Makefile && test -s /app/backup_data/manifest.txt && test -s /app/libnetconf/net_parse.c && test -x /opt/oracle/validate_ip_format_oracle && test -s /home/user/.ssh/id_rsa && test -s /home/user/.ssh/authorized_keys && command -v sshd && command -v gcc && printf "original_minicalc_backup_ssh_fixtures_present\\n"',
    'task_000002_81d660f3': 'test -s /home/user/api_server.py && test -s /home/user/lb.py && test -s /home/user/.config/systemd/user/api.service && test -s /home/user/.config/systemd/user/tunnel.service && test -s /home/user/.config/systemd/user/lb.service && test ! -e /home/user/tunnel.py && command -v curl && command -v systemctl && printf "original_systemd_units_and_intended_missing_tunnel_preserved\\n"',
    'task_000002_8be5378a': 'test -s /app/fixtures/audio.wav && test -s /app/fixtures/audio.label.txt && test -s /app/voicemail.wav && test -s /home/user/aligner.py && test -x /app/oracle_aligner.py && command -v espeak && printf "original_audio_aligner_fixtures_present\\n"',
    'task_000003_2a1af405': 'test -s /app/fixtures/audio.wav && test -s /app/fixtures/audio.label.txt && test -s /app/alert_019.wav && test -s /app/backup_catalog.db && command -v espeak && printf "original_audio_sqlite_fixtures_present\\n"',
    'task_000003_b73a4413': 'test -s /home/user/edge_daemon.cpp && test -x /home/user/client.py && test -d /home/user/run && test -d /home/user/data && test -d /home/user/backups && command -v g++ && printf "original_edge_daemon_client_fixtures_present\\n"',
    'task_000004_aeddda76': 'test -s /home/user/incoming/archive1.tar.gz && test -s /home/user/incoming/archive2.tar.gz && test -s /home/user/incoming/archive3.tar.gz && test -d /home/user/processed && python3 -c ' + shlex.quote("import tarfile,json;expected=[['file1.txt','dir/file2.txt'],['safe.txt','../malicious.txt'],['/etc/passwd','log/safe.log']];actual=[tarfile.open('/home/user/incoming/archive%d.tar.gz'%i).getnames() for i in (1,2,3)];assert actual==expected;print(json.dumps(dict(original_public_archive_members=actual)))"),
    'task_000004_b4949f3f': 'test -s /app/fixtures/audio.wav && test -s /app/fixtures/audio.label.txt && test -s /app/chime_recording.wav && python3 -c ' + shlex.quote("import wave,json;w=wave.open('/app/chime_recording.wav');v=dict(rate=w.getframerate(),frames=w.getnframes(),channels=w.getnchannels(),sample_bytes=w.getsampwidth());assert v==dict(rate=16000,frames=32000,channels=1,sample_bytes=2);print(json.dumps(v))"),
    'task_000005_162ed362': 'test -s /app/fixtures/minicalc/minicalc.c && test -s /app/fixtures/minicalc/Makefile && test -s /app/datashaper-1.2.0/worker.py && test -s /app/datashaper-1.2.0/Makefile && test -s /home/user/.config/systemd/user/datashaper.service && test -x /app/oracle_transform && command -v iptables && command -v systemctl && command -v make && printf "original_datashaper_systemd_minicalc_fixtures_present\\n"',
    'task_000005_ceefb305': 'test -x /home/user/incoming/sys_monitor && test -x /home/user/incoming/db_sync && test -s /home/user/incoming/legacy_log.iso88591 && test -d /home/user/backup_parts && command -v gcc && printf "original_backup_binaries_iso_fixture_present\\n"',
    'task_000006_74a36316': 'test -s /app/fixtures/video.mp4 && test -s /app/fixtures/video.label.txt && test -s /app/trajectory_test.mp4 && test -s /home/user/vision_math/server.cpp && command -v ffmpeg && command -v g++ && python3 -c ' + shlex.quote("from pathlib import Path;import json;b=Path('/home/user/vision_math/httplib.h').read_bytes();assert len(b)>10000 and b'namespace httplib' in b and b'class Server' in b and b'<html' not in b[:256].lower();print(json.dumps(dict(original_public_httplib_header_bytes=len(b),cpp_header_canary=True)))") + ' && ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of json /app/trajectory_test.mp4',
    'task_000006_93ea43e6': 'test -s /home/user/config_backups/archive1.zip && test -s /home/user/config_backups/archive2.zip && command -v jq && python3 -c ' + shlex.quote("import zipfile,json;actual=[zipfile.ZipFile('/home/user/config_backups/archive%d.zip'%i).namelist() for i in (1,2)];assert actual==[['tar1.tar.gz','tar2.tar.gz'],['tar3.tar.gz','tar4.tar.gz']];print(json.dumps(dict(original_nested_archive_members=actual)))"),
    'task_000007_654ab1c7': 'test -s /home/user/data/events.jsonl && test -d /home/user/output && test "$(wc -l < /home/user/data/events.jsonl)" -eq 17 && printf "original_events_17_lines_fixture_present\\n"',
    'task_000007_eadb8636': 'test -s /app/fixtures/oracle && test -s /app/fixtures/binary.algo.txt && test -x /app/cleaner_oracle && command -v gcc && printf "original_public_binary_cleaner_fixtures_present\\n"',
}


def utc():
    return datetime.now(timezone.utc).isoformat()


class PublicDockerfileAgentBayEnvironment(RefillAgentBayEnvironment):
    """Collector-only original-Dockerfile build and declared resource limits."""

    def __init__(self, *args, native_image_cache=ROOT / 'artifacts/tmax_native_training_image_cache_20261011',
                 retry_original_public_setup=False, retry_original_public_base=False, warm_start_original_image=None,
                 apt_https_transport=False, public_setup_wheel_manifest=None, preserve_prepared_image=False,
                 native_build_cache_record=None, native_original_prefix_stage=False,
                 preserve_original_public_helper_transport=False, **kwargs):
        self.native_image_cache = Path(native_image_cache)
        self.retry_original_public_setup = retry_original_public_setup
        self.retry_original_public_base = retry_original_public_base
        self.warm_start_original_image = Path(warm_start_original_image) if warm_start_original_image else None
        self.apt_https_transport = apt_https_transport
        self.public_setup_wheel_manifest = Path(public_setup_wheel_manifest) if public_setup_wheel_manifest else None
        self.preserve_prepared_image = preserve_prepared_image
        self.native_build_cache_record = Path(native_build_cache_record) if native_build_cache_record else None
        self.native_original_prefix_stage = native_original_prefix_stage
        self.preserve_original_public_helper_transport = preserve_original_public_helper_transport
        self._preserve_original_package_transport = False
        super().__init__(*args, **kwargs)

    def _resolve_image(self):
        return super()._resolve_image() or ('tmax-public-original:' + self.environment_dir.parent.name)

    def _write_preparation_progress(self, phase):
        (self.trial_paths.trial_dir / 'native_preparation_progress.json').write_text(json.dumps(dict(
            phase=phase, at=utc(), vm_session=self._session.session_id,
            environment_source=str(self.environment_dir), model_calls=0), indent=2) + '\n')

    async def _ensure_docker(self):
        self._write_preparation_progress('preparing_vm_docker')
        await super()._ensure_docker()
        self._write_preparation_progress('vm_docker_prepared')

    async def _exec_background(self, command, *, cwd, env, user, deadline_sec):
        # Standard native helper apt/pip subprocesses must inherit the same
        # explicitly direct download policy as the original public replay.
        return await super()._exec_background('unset ' + ' '.join(PROXY_NAMES) + '; ' + command,
            cwd=cwd, env=env, user=user, deadline_sec=deadline_sec)

    async def _vm_exec(self, command: str, *, timeout_sec: int = 120):
        if (self._preserve_original_package_transport and 'echo MIRROR_CONFIG_DONE' in command
                and 's|archive.ubuntu.com|mirrors.aliyun.com|g' in command):
            # The infrastructure adapter bypasses only the parent's mirror
            # rewrite RPC. All normal helper apt validation/install/ready
            # checks and uv transport still run unmodified afterwards.
            command = 'sudo docker exec ' + shlex.quote(self._container_name) + ' sh -c ' + shlex.quote('unset ' + ' '.join(PROXY_NAMES) + '; printf "ORIGINAL_PUBLIC_APT_AND_PIP_TRANSPORT_PRESERVED\\nMIRROR_CONFIG_DONE\\n"')
        return await super()._vm_exec(command, timeout_sec=timeout_sec)

    async def _pull_image(self, image):
        if self.task_env_config.docker_image:
            return await super()._pull_image(image)
        from scripts.cache_tmax_native_training_images import export_native_image, import_native_image
        cache_from = ''
        prefix_record = None
        if self.native_build_cache_record:
            base_record = json.loads(self.native_build_cache_record.read_text())
            if base_record.get('scope') != 'Original public common base prefix only; no task fixtures':
                raise RuntimeError('Build cache is not an audited original public base prefix')
            original_base = self.environment_dir / 'base_install.sh'
            common_base = ROOT / 'data/tmax_executable_training_tasks_20261011/task_000000_c19dda5b/environment/base_install.sh'
            if not original_base.exists() or original_base.read_bytes() != common_base.read_bytes():
                raise RuntimeError('Native build base cache does not match the unmodified original script')
            await import_native_image(self, base_record['image'], base_record, allow_exported_failed_setup=True)
            prefix_record = base_record
            if not self.native_original_prefix_stage:
                cache_from = ' --cache-from ' + shlex.quote(base_record['image'])
        if self.warm_start_original_image:
            record = json.loads(self.warm_start_original_image.read_text())
            self._write_preparation_progress('uploading_and_loading_original_failed_setup_image')
            imported = await import_native_image(self, image, record, allow_exported_failed_setup=True)
            self.build_report = dict(phase='loaded_original_failed_setup_image_for_bounded_transport_retry',
                                     started_at=utc(), original_setup_failed=True, **imported)
            self._write_preparation_progress('loaded_original_failed_setup_image')
            return
        cache_record = self.native_image_cache / (image.rsplit(':', 1)[1] + '.json')
        if cache_record.exists():
            record = json.loads(cache_record.read_text())
            if record['phase'] == 'ready':
                imported = await import_native_image(self, image, record)
                self.build_report = dict(phase='loaded_exact_original_native_archive', started_at=utc(), **imported)
                return
        self.build_report = {'phase': 'uploading_original_environment', 'started_at': utc()}
        directory = self.trial_paths.trial_dir
        (directory / 'original_Dockerfile.bytes').write_bytes((self.environment_dir / 'Dockerfile').read_bytes())
        provenance = directory / 'native_build_progress.json'
        def progress():
            provenance.write_text(json.dumps(dict(self.build_report,
                vm_session=self._session.session_id, environment_source=str(self.environment_dir)), indent=2) + '\n')
        progress()
        archive = directory / 'original_environment.tar'
        with tarfile.open(archive, 'w') as handle:
            for path in sorted(self.environment_dir.iterdir()):
                handle.add(path, arcname=path.name)
        vm_directory = '/tmp/tmax-original-build-' + self.session_id
        vm_archive = vm_directory + '.tar'
        await self._upload_to_vm(str(archive), vm_archive)
        command = 'mkdir -p ' + shlex.quote(vm_directory) + ' && tar -xf ' + shlex.quote(vm_archive) + ' -C ' + shlex.quote(vm_directory)
        result = await self._vm_exec(command, timeout_sec=120)
        if result.return_code:
            raise RuntimeError('Original environment extraction failed: ' + (result.stderr or ''))
        # Pull only the base declared by the original Dockerfile. The build
        # context and package specifications are not rewritten.
        base = next(line.split()[1] for line in (self.environment_dir / 'Dockerfile').read_text().splitlines() if line.strip().upper().startswith('FROM '))
        await super()._pull_image(base)
        self.build_report.update(phase='building_original_dockerfile', base_image=base)
        progress()
        prefix = 'unset ' + ' '.join(PROXY_NAMES) + '; '
        dockerfile_flag = ''
        if self.native_original_prefix_stage:
            if not prefix_record:
                raise RuntimeError('An audited original prefix archive is required for direct stage reuse')
            lines = (self.environment_dir / 'Dockerfile').read_text().splitlines(keepends=True)
            split = next(i for i, line in enumerate(lines) if line.startswith('COPY _fixtures/'))
            original_common = ROOT / 'data/tmax_executable_training_tasks_20261011/task_000000_c19dda5b/environment/Dockerfile'
            common_lines = original_common.read_text().splitlines(keepends=True)
            common_split = next(i for i, line in enumerate(common_lines) if line.startswith('COPY _fixtures/'))
            if ''.join(lines[:split]) != ''.join(common_lines[:common_split]):
                raise RuntimeError('Task original Dockerfile prefix differs from the exact retained source prefix')
            inspect = await self._vm_exec('sudo docker image inspect --format ' + shlex.quote('{{json .}}') + ' ' + shlex.quote(prefix_record['image']), timeout_sec=30)
            native_config = json.loads(inspect.stdout)
            declared = json.loads((ROOT / 'artifacts/tmax_c19_original_common_base_layer_audit_20261011.json').read_text())['config']
            if len(native_config['RootFS']['Layers']) != 3 or any(native_config['Config'].get(k) != declared.get(k) for k in ('Env', 'Cmd', 'Labels')):
                raise RuntimeError('Imported original prefix configuration does not match the retained native source')
            absence = await self._vm_exec('sudo docker run --rm --cpus 1 --memory 2048m --network none --entrypoint sh ' + shlex.quote(prefix_record['image']) + ' -c ' + shlex.quote('test ! -e /app/bug_report.png && test ! -e /app/fixtures/image.png && test ! -e /home/user/telemetry_repo && test ! -e /home/user/data.csv && test ! -e /tmp/post_install.sh && printf "ORIGINAL_BASE_PREFIX_NO_FOREIGN_TASK_FIXTURES\\n"'), timeout_sec=60)
            if absence.return_code:
                raise RuntimeError('Original base prefix contains a foreign task fixture')
            repair_recipe = ''
            stage_repair = None
            if self.public_setup_wheel_manifest and self.retry_original_public_base:
                wheel_meta = json.loads(self.public_setup_wheel_manifest.read_text())
                if wheel_meta['phase'] != 'ready_for_native_base_install' or not wheel_meta['all_wheels_native_tag_compatible'] or not wheel_meta.get('full_native_dependency_closure_passed'):
                    raise RuntimeError('Original common-stage native wheel closure is not ready')
                original_specs = []
                for line in (self.environment_dir / 'base_install.sh').read_text().replace('\\\n', ' ').splitlines():
                    words = shlex.split(line.strip())
                    if words[:2] == ['pip3', 'install'] and '--index-url' not in words:
                        original_specs.extend(word for word in words[2:] if word != '--no-cache-dir')
                if wheel_meta['requirements'] != original_specs:
                    raise RuntimeError('Common-stage transport changed original base requirement specs')
                bundle = directory / 'original_common_base_wheels.tar'
                with tarfile.open(bundle, 'w') as handle:
                    for wheel in wheel_meta['wheels']:
                        path = Path(wheel['file'])
                        handle.add(path, arcname=path.name)
                remote_root = await asyncio.to_thread(self._session.file_system.get_file_transfer_context_path)
                remote_wheels = remote_root.rstrip('/') + '/tmax-original-common-base-wheels.tar'
                self._session.file_system._ensure_file_transfer()._http_timeout = 600.
                sent = await asyncio.to_thread(self._session.file_system.upload_file, str(bundle), remote_wheels,
                                              wait=True, wait_timeout=600., poll_interval=3.)
                if not sent.success:
                    raise RuntimeError('Original common-stage target wheel transfer failed')
                context_wheels = vm_directory + '/.tmax-public-base-wheels'
                staged = await self._vm_exec('mkdir -p ' + shlex.quote(context_wheels) + ' && tar -xf ' + shlex.quote(remote_wheels) + ' -C ' + shlex.quote(context_wheels), timeout_sec=120)
                if staged.return_code:
                    raise RuntimeError('Original common-stage target wheels could not be staged')
                modules = ['pytest', 'flask', 'requests', 'yaml', 'toml', 'numpy', 'scipy', 'sklearn', 'pandas', 'PIL', 'imageio', 'matplotlib', 'Bio', 'bs4', 'lxml', 'PyInstaller', 'Cython', 'pybind11', 'cffi', 'sympy', 'networkx', 'cryptography', 'redis', 'psycopg2', 'serial', 'paramiko', 'torch', 'torchvision']
                imports = 'import importlib;[importlib.import_module(n) for n in ' + repr(modules) + ']'
                repair_recipe = ('COPY base_install.sh /tmp/tmax-original-common-base-install.sh\n'
                    'COPY .tmax-public-base-wheels /tmp/tmax-public-base-wheels\n'
                    'RUN unset ' + ' '.join(PROXY_NAMES) + '; PIP_NO_INDEX=1 PIP_FIND_LINKS=/tmp/tmax-public-base-wheels PIP_DEFAULT_TIMEOUT=600 PIP_RETRIES=3 bash /tmp/tmax-original-common-base-install.sh && python3 -c ' + shlex.quote(imports) + ' && rm -rf /tmp/tmax-public-base-wheels /tmp/tmax-original-common-base-install.sh\n')
                stage_repair = dict(original_base_script_modified=False, requirement_specs_equal=True,
                    wheel_manifest=str(self.public_setup_wheel_manifest), uploaded_bytes=sent.bytes_sent,
                    repair_order='Original base dependencies repaired before original fixture COPY/public post',
                    native_28_imports_required_inside_build=True, proxies_unset=True,
                    versions=[dict(package=row['package'], version=row['version']) for row in wheel_meta['wheels']])
            recipe = 'FROM ' + prefix_record['image'] + '\n' + repair_recipe + ''.join(lines[split:])
            local_recipe = directory / 'native_original_prefix_stage.Dockerfile'
            local_recipe.write_text(recipe)
            remote_recipe = vm_directory + '/.tmax-native-original-prefix-stage.Dockerfile'
            staged = await self._vm_exec('printf %s ' + shlex.quote(recipe) + ' > ' + shlex.quote(remote_recipe), timeout_sec=30)
            if staged.return_code:
                raise RuntimeError('Could not stage independent original-prefix transport recipe')
            dockerfile_flag = ' -f ' + shlex.quote(remote_recipe)
            self.build_report['native_original_prefix_stage'] = dict(validated=True,
                original_dockerfile_modified=False, original_prefix_bytes_equal=True,
                filesystem_layer_bytes_rewritten=False, retained_original_layer_count=3,
                original_suffix_bytes_preserved=True, imported_config_matches_original=True,
                foreign_task_fixtures_absent=True, native_absence_canary_stdout=absence.stdout,
                independent_recipe=str(local_recipe), full_original_dockerfile_verbatim_built=False,
                original_common_base_dependency_repair_before_public_post=stage_repair,
                provenance='Direct reuse of exact exported original common stage; original COPY/public post suffix unchanged')
            self.build_report['phase'] = 'building_unchanged_original_suffix_from_exact_original_prefix'
            progress()
        direct_build_args = ''.join(' --build-arg ' + key + '=' for key in PROXY_NAMES)
        result = await self._vm_exec(prefix + 'sudo docker build' + direct_build_args + cache_from + dockerfile_flag + ' -t ' + shlex.quote(image) + ' ' + shlex.quote(vm_directory), timeout_sec=7200)
        (directory / 'original_docker_build.stdout').write_text(result.stdout or '')
        (directory / 'original_docker_build.stderr').write_text(result.stderr or '')
        self.build_report.update(phase='build_finished', ended_at=utc(), return_code=result.return_code)
        if cache_from:
            lines = (result.stdout or '').splitlines()
            original_base_step = next((i for i, line in enumerate(lines) if 'RUN bash /tmp/base_install.sh && rm /tmp/base_install.sh' in line), None)
            self.build_report['original_base_cache_hit'] = original_base_step is not None and any('Using cache' in line for line in lines[original_base_step + 1:original_base_step + 4])
            self.build_report['original_base_cache_record'] = str(self.native_build_cache_record)
            if not self.build_report['original_base_cache_hit']:
                raise RuntimeError('Unmodified original common base did not actually use the imported native cache')
        progress()
        if result.return_code:
            raise RuntimeError('Original Dockerfile build failed; see saved build output')
        try:
            self.build_report['native_cache_export'] = await export_native_image(self, image, self.native_image_cache)
        except Exception as error:
            # Cache transport cannot turn a valid native build into a task
            # failure. The export helper preserves its own concrete error.
            self.build_report['native_cache_export_error'] = f'{type(error).__name__}: {error}'
        progress()

    def _container_process_override(self):
        cpus = self.task_env_config.cpus
        memory = self.task_env_config.memory_mb
        return f'--cpus {float(cpus)} --memory {int(memory)}m ', ''

    async def _configure_container_package_mirrors(self):
        self._write_preparation_progress('preparing_standard_native_apt_and_helpers')
        if self.native_original_prefix_stage and self.preserve_original_public_helper_transport:
            original_sources = await self._vm_exec('sudo docker exec ' + shlex.quote(self._container_name) + ' sh -c ' + shlex.quote("grep -E '^(deb |URIs:)' /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources 2>/dev/null || true"), timeout_sec=30)
            source_text = original_sources.stdout or ''
            if 'archive.ubuntu.com' not in source_text or 'mirrors.aliyun.com' in source_text:
                raise RuntimeError('Original prefix helper transport is not the original public Ubuntu source')
            self.build_report['standard_helper_transport_adapter'] = dict(original_public_source_uris_preserved=True,
                source_uris=source_text, helper_package_specs_unchanged=True,
                normal_signed_apt_update_required=True, proxy_environment_unset=True,
                standard_framework_mirror_rewrite_bypassed=True,
                scope='Native preparation infrastructure; actor original public files/specs remain unchanged')
            self._preserve_original_package_transport = True
            try:
                await super()._configure_container_package_mirrors()
            finally:
                self._preserve_original_package_transport = False
            self._write_preparation_progress('standard_native_helpers_prepared_original_public_transport')
            return
        # Reuse only already-downloaded public index bytes under the new URI
        # cache names. Parent apt-get update still verifies signed metadata
        # and decides which entries to retain or replace normally.
        alias_script = 'for f in /var/lib/apt/lists/archive.ubuntu.com_ubuntu_* /var/lib/apt/lists/security.ubuntu.com_ubuntu_*; do test -f "$f" || continue; b=${f##*/}; suffix=${b#*_ubuntu_}; destination=/var/lib/apt/lists/mirrors.aliyun.com_ubuntu_$suffix; test -e "$destination" || cp -p "$f" "$destination"; done; printf "ORIGINAL_APT_INDEX_BYTES_REUSED_NORMAL_VERIFICATION_REQUIRED\\n"'
        reused = await self._vm_exec('sudo docker exec ' + shlex.quote(self._container_name) + ' sh -c ' + shlex.quote(alias_script), timeout_sec=30)
        self.build_report['original_public_apt_index_byte_reuse'] = dict(return_code=reused.return_code,
            file_contents_modified=False, normal_signed_apt_update_required=True, stdout=reused.stdout)
        if reused.return_code:
            raise RuntimeError('Could not stage original public apt index byte cache')
        if self.apt_https_transport:
            # Explicit, separately recorded transport experiment. HTTPS is
            # not assumed faster than HTTP on other objects or machines.
            rewrite = "sed -i 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g; s|http://security.ubuntu.com|https://security.ubuntu.com|g; s|http://mirrors.aliyun.com|https://mirrors.aliyun.com|g' /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources 2>/dev/null; true"
            prepared = await self._vm_exec('sudo docker exec ' + shlex.quote(self._container_name) + ' sh -c ' + shlex.quote(rewrite), timeout_sec=30)
            if prepared.return_code:
                raise RuntimeError('Could not select HTTPS package transport')
        await super()._configure_container_package_mirrors()
        self._write_preparation_progress('standard_native_helpers_prepared')

    async def _after_container_started(self):
        self._write_preparation_progress('preparing_native_container')
        await super()._after_container_started()
        if not (self.retry_original_public_setup or self.retry_original_public_base):
            if self.preserve_prepared_image:
                from scripts.cache_tmax_native_training_images import export_native_image
                self._write_preparation_progress('preserving_original_native_prepared_image')
                image = self._resolve_image()
                committed = await self._vm_exec('sudo docker commit --pause=true ' + shlex.quote(self._container_name) + ' ' + shlex.quote(image), timeout_sec=600)
                if committed.return_code:
                    raise RuntimeError('Could not preserve original prepared image')
                self.build_report['native_cache_export'] = await export_native_image(self, image, self.native_image_cache)
            return
        base_only = self.retry_original_public_base
        task_name = self.environment_dir.parent.name
        if (base_only and task_name not in COMMON_BASE_TASKS) or (not base_only and task_name != 'task_000001_1a03ebc5'):
            raise ValueError('The bounded source replay is declared only for the failed fixed-seed CSV environment')
        from scripts.cache_tmax_native_training_images import export_native_image
        original = self.environment_dir / ('base_install.sh' if base_only else 'post_install.sh')
        destination = '/tmp/tmax-original-public-base-install.sh' if base_only else '/tmp/tmax-original-public-post-install.sh'
        await self.upload_file(original, destination)
        base_before = None
        if base_only:
            state_program = "import importlib.metadata as m,json,os,subprocess;print(json.dumps(dict(home_mode=oct(os.stat('/home/user').st_mode&0o777)[2:],git_commits=int(subprocess.check_output(['git','-c','safe.directory=/home/user/telemetry_repo','-C','/home/user/telemetry_repo','rev-list','--count','HEAD'])) if os.path.isdir('/home/user/telemetry_repo/.git') else None,cpu_packages={n:m.version(n) for n in ['torch','torchvision']})))"
            observed = await self.exec('python3 -c ' + shlex.quote(state_program), cwd='/', timeout_sec=30)
            if observed.return_code:
                raise RuntimeError('Could not record original public Git/CPU package/permission state')
            base_before = json.loads(observed.stdout)
            if task_name == 'task_000000_c19dda5b' and base_before['git_commits'] != 200:
                raise RuntimeError('Original public Git fixture does not have its declared 200 commits')
        install_environment = 'PIP_DEFAULT_TIMEOUT=600 PIP_RETRIES=3 '
        wheel_transport = None
        if self.public_setup_wheel_manifest:
            self._write_preparation_progress('staging_native_target_wheels')
            wheel_meta = json.loads(self.public_setup_wheel_manifest.read_text())
            expected_phase = 'ready_for_native_base_install' if base_only else 'ready_for_native_install'
            if wheel_meta['phase'] != expected_phase or not wheel_meta['all_wheels_native_tag_compatible'] or not wheel_meta.get('full_native_dependency_closure_passed'):
                raise RuntimeError('Original public requirement wheel cache is not native-target compatible')
            original_specs = []
            for line in original.read_text().replace('\\\n', ' ').splitlines():
                words = shlex.split(line.strip())
                if words[:2] == ['pip3', 'install']:
                    if base_only and '--index-url' in words:
                        continue
                    original_specs.extend(word for word in words[2:] if word != '--no-cache-dir')
            if wheel_meta['requirements'] != original_specs:
                raise RuntimeError('Wheel preparation changed the original package specifiers')
            bundle = self.trial_paths.trial_dir / 'original_public_setup_wheels.tar'
            with tarfile.open(bundle, 'w') as handle:
                for wheel in wheel_meta['wheels']:
                    path = Path(wheel['file'])
                    handle.add(path, arcname=path.name)
            prefix = await asyncio.to_thread(self._session.file_system.get_file_transfer_context_path)
            remote = prefix.rstrip('/') + '/tmax-original-public-wheels.tar'
            self._session.file_system._ensure_file_transfer()._http_timeout = 600.
            sent = await asyncio.to_thread(self._session.file_system.upload_file, str(bundle), remote,
                                          wait=True, wait_timeout=600., poll_interval=3.)
            if not sent.success:
                raise RuntimeError('Native-target wheel SDK transfer failed: ' + str(sent.error_message))
            copied = await self._vm_exec('sudo docker cp ' + shlex.quote(remote) + ' ' + shlex.quote(self._container_name + ':/tmp/tmax-public-wheels.tar'), timeout_sec=120)
            if copied.return_code:
                raise RuntimeError('Native-target wheels could not be staged in the disposable container')
            unpacked = await self.exec('mkdir -p /tmp/tmax-public-wheels && tar -xf /tmp/tmax-public-wheels.tar -C /tmp/tmax-public-wheels', cwd='/', timeout_sec=120)
            if unpacked.return_code:
                raise RuntimeError('Native-target wheels could not be unpacked')
            install_environment += 'PIP_NO_INDEX=1 PIP_FIND_LINKS=/tmp/tmax-public-wheels '
            wheel_transport = dict(original_specs=original_specs, manifest=str(self.public_setup_wheel_manifest),
                                   uploaded_bytes=sent.bytes_sent, native_target=wheel_meta['native_python'],
                                   versions=[dict(package=row['package'], version=row['version']) for row in wheel_meta['wheels']])
        # Source replay changes only the download transport/timeout, not the
        # original package specifiers or fixed-seed fixture-generation code.
        self._write_preparation_progress('replaying_original_public_setup')
        result = await self.exec('unset ' + ' '.join(PROXY_NAMES) + '; ' + install_environment + 'bash ' + shlex.quote(destination),
                                cwd='/', timeout_sec=3600, user='root')
        directory = self.trial_paths.trial_dir
        (directory / 'original_public_setup_retry.stdout').write_text(result.stdout or '')
        (directory / 'original_public_setup_retry.stderr').write_text(result.stderr or '')
        if base_only:
            restored = await self.exec('chmod ' + shlex.quote(base_before['home_mode']) + ' /home/user', cwd='/', timeout_sec=30)
            if restored.return_code:
                raise RuntimeError('Could not preserve original post-install home permission profile')
            after = await self.exec('python3 -c ' + shlex.quote(state_program), cwd='/', timeout_sec=30)
            if after.return_code or json.loads(after.stdout) != base_before:
                raise RuntimeError('Original Git fixture, CPU package versions, or post-install permissions changed')
        self.build_report['original_public_setup_retry'] = dict(return_code=result.return_code,
            original_script=str(original), script_modified=False, fixed_seed_preserved=not base_only,
            public_post_install_replayed=not base_only, original_base_state_preserved=base_before,
            proxies_unset=True, pip_default_timeout=600, pip_retries=3,
            transport='Existing standard AgentBay Aliyun apt; SDK staged native-target wheels' if wheel_transport else 'Existing standard AgentBay container Aliyun apt/pip mirrors',
            native_target_wheel_transport=wheel_transport)
        fixture_command = FIXTURE_COMMANDS[task_name] if base_only else 'test -s /home/user/data.csv && test -s /home/user/plot.py'
        fixtures = await self.exec(fixture_command, cwd='/', timeout_sec=30)
        if result.return_code or fixtures.return_code:
            raise RuntimeError('Original fixed-seed public setup retry did not produce the original fixtures')
        removed = await self.exec('rm -rf /tmp/tmax-public-wheels /tmp/tmax-public-wheels.tar /tmp/tmax-original-public-post-install.sh /tmp/tmax-original-public-base-install.sh', cwd='/', timeout_sec=30)
        if removed.return_code:
            raise RuntimeError('Could not remove public setup transport staging files')
        image = self._resolve_image()
        self._write_preparation_progress('preserving_original_public_setup_image')
        committed = await self._vm_exec('sudo docker commit --pause=true ' + shlex.quote(self._container_name) + ' ' + shlex.quote(image), timeout_sec=600)
        if committed.return_code:
            raise RuntimeError('Could not preserve the transport-retried public environment image')
        self.build_report['native_cache_export'] = await export_native_image(self, image, self.native_image_cache)


async def probe(name, manifest, save, run_label='', retry_original_setup=False, selected_wheel_manifest=None, retry_original_base=False, preparation_image_record=None):
    row = {'name': name, 'phase': 'starting', 'started_at': utc(), 'model_calls': 0,
           'hidden_tests_uploaded': False, 'original_sources_modified': False,
           'proxy_environment_unset': True, 'cleanup_complete': False}
    manifest['tasks'][name] = row
    row['frozen_protocol_split'] = manifest.get('frozen_splits', {}).get(name)
    save()
    task = Task(TASK_ROOT / name)
    row['original_time_limits'] = {'actor_seconds': task.config.agent.timeout_sec,
                                   'verifier_seconds': task.config.verifier.timeout_sec}
    suffix = ('_' + run_label) if run_label else ''
    paths = TrialPaths(ROOT / 'artifacts' / ('tmax_env_probe_' + name + suffix + '_20261011'))
    paths.mkdir()
    kwargs = json.loads(TEMPLATE.read_text())['environment']['kwargs'].copy()
    kwargs.pop('hf_endpoint', None)
    kwargs['score_before_artifact_collection'] = False
    kwargs['docker_image'] = 'tmax-public-original:' + name
    kwargs.update(RUN_OVERRIDES)
    if preparation_image_record:
        kwargs.update(warm_start_original_image=Path(preparation_image_record), preserve_prepared_image=True,
                      native_image_cache=ROOT / 'artifacts/tmax_native_training_image_cache_prepared_warm_20261011')
    if retry_original_setup or retry_original_base:
        kwargs.update(retry_original_public_setup=retry_original_setup, retry_original_public_base=retry_original_base)
        old_image = ROOT / 'artifacts/tmax_native_training_image_cache_20261011' / (name + '.json')
        if old_image.exists():
            kwargs['warm_start_original_image'] = old_image
        if 'native_image_cache' not in RUN_OVERRIDES:
            kwargs['native_image_cache'] = ROOT / 'artifacts' / ('tmax_native_training_image_cache_public_base_retry_20261011' if retry_original_base else 'tmax_native_training_image_cache_transport_retry_20261011')
        wheel_manifest = Path(selected_wheel_manifest) if selected_wheel_manifest else ROOT / 'artifacts/tmax_public_setup_wheel_cache_20261011' / name / 'manifest.json'
        if wheel_manifest.exists() and json.loads(wheel_manifest.read_text())['phase'] == ('ready_for_native_base_install' if retry_original_base else 'ready_for_native_install'):
            kwargs['public_setup_wheel_manifest'] = wheel_manifest
    env = PublicDockerfileAgentBayEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='tmax-public-original', session_id='tmax-probe-' + name + suffix,
        trial_paths=paths, task_env_config=task.config.environment, **kwargs)
    row['declared_resources'] = {'cpus': task.config.environment.cpus, 'memory_mb': task.config.environment.memory_mb}
    row['original_fixture_note'] = ('Public original post_install.sh generates /home/user/.truth.json; '
        'the probe does not read its content. This original accessible fixture is not a hidden-test upload.'
        if name == 'task_000000_f8baca82' else 'Original public fixture generation preserved; no reward file read.')
    started = time.monotonic()
    try:
        row['phase'] = 'native_build_and_prepare'; save()
        print('TMAX_NATIVE_START', name, flush=True)
        await env.start(force_build=True)
        row.update(phase='zero_model_canaries', vm_session=env._session.session_id,
                   container=env._container_name, build=env.build_report)
        save()
        resource = await env._vm_exec('sudo docker inspect --format ' + shlex.quote('{{json .HostConfig}}') + ' ' + shlex.quote(env._container_name), timeout_sec=30)
        config = json.loads(resource.stdout)
        row['actual_resources'] = {key: config.get(key) for key in ('Memory', 'MemorySwap', 'NanoCpus', 'CpuQuota', 'CpuPeriod', 'CpusetCpus')}
        row['resources_enforced'] = config['Memory'] == int(task.config.environment.memory_mb) * 1024 * 1024 and config['NanoCpus'] == int(float(task.config.environment.cpus) * 1_000_000_000)
        result = await env.exec(FIXTURE_COMMANDS[name], cwd='/', timeout_sec=30)
        row['fixtures'] = {'return_code': result.return_code, 'stdout': result.stdout, 'stderr': result.stderr}
        row['fixtures_present'] = result.return_code == 0
        modules = {
            'task_000001_1a03ebc5': ['pytest', 'pandas', 'numpy', 'sklearn', 'scipy', 'matplotlib'],
            'task_000000_f8baca82': ['pytest', 'networkx', 'pandas', 'scipy'],
            'task_000007_654ab1c7': ['pytest', 'networkx'],
            'task_000000_c19dda5b': ['pytest', 'flask', 'requests', 'yaml', 'toml', 'numpy', 'scipy', 'sklearn', 'pandas', 'PIL', 'imageio', 'matplotlib', 'Bio', 'bs4', 'lxml', 'PyInstaller', 'Cython', 'pybind11', 'cffi', 'sympy', 'networkx', 'cryptography', 'redis', 'psycopg2', 'serial', 'paramiko', 'torch', 'torchvision'],
        }.get(name, ['pytest'])
        if name in COMMON_BASE_TASKS:
            modules = ['pytest', 'flask', 'requests', 'yaml', 'toml', 'numpy', 'scipy', 'sklearn', 'pandas', 'PIL', 'imageio', 'matplotlib', 'Bio', 'bs4', 'lxml', 'PyInstaller', 'Cython', 'pybind11', 'cffi', 'sympy', 'networkx', 'cryptography', 'redis', 'psycopg2', 'serial', 'paramiko', 'torch', 'torchvision']
        program = 'import importlib,json; print(json.dumps({name:getattr(importlib.import_module(name),"__version__",None) for name in ' + repr(modules) + '}))'
        imports = await env.exec('python3 -c ' + shlex.quote(program), cwd='/', timeout_sec=120)
        row['original_post_install_package_imports'] = dict(modules=modules, return_code=imports.return_code,
                                                           stdout=imports.stdout, stderr=imports.stderr)
        row['original_post_install_packages_importable'] = imports.return_code == 0
        cgroup = await env.exec('for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us; do if test -f "$f"; then printf "%s=" "$f"; cat "$f"; fi; done', cwd='/', timeout_sec=30)
        row['cgroup_evidence'] = {'return_code': cgroup.return_code, 'stdout': cgroup.stdout}
        values = dict(line.split('=', 1) for line in (cgroup.stdout or '').splitlines() if '=' in line)
        memory = values.get('/sys/fs/cgroup/memory.max', values.get('/sys/fs/cgroup/memory/memory.limit_in_bytes'))
        if '/sys/fs/cgroup/cpu.max' in values:
            quota, period = values['/sys/fs/cgroup/cpu.max'].split()
        else:
            quota, period = values.get('/sys/fs/cgroup/cpu/cpu.cfs_quota_us'), values.get('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
        row['kernel_limits_match_declared_resources'] = memory == str(int(task.config.environment.memory_mb) * 1024 * 1024) and quota not in (None, 'max') and period is not None and int(quota) / int(period) == float(task.config.environment.cpus)
        session = TmuxSession(session_name='tmax-original-canary', environment=env,
                              logging_path=Path('/logs/agent/tmax-original-canary.pane'),
                              local_asciinema_recording_path=None,
                              remote_asciinema_recording_path=None, user=env.default_user)
        await session.start()
        await session.send_keys(['printf "TMAX_TMUX_READY\\n"', 'Enter'], min_timeout_sec=1)
        result = await env.exec("tmux capture-pane -p -t tmax-original-canary", cwd='/', timeout_sec=30)
        row['tmux'] = {'return_code': result.return_code, 'stdout': result.stdout, 'stderr': result.stderr}
        row['tmux_working'] = result.return_code == 0 and 'TMAX_TMUX_READY' in result.stdout
        absent = await env.exec('test ! -e /tests/test.sh && test ! -e /tests/test_final_state.py && test ! -e /solution/solve.sh', cwd='/', timeout_sec=30)
        row['hidden_tests_absent'] = absent.return_code == 0
        row['passed'] = all(row[k] for k in ('resources_enforced', 'kernel_limits_match_declared_resources', 'fixtures_present', 'original_post_install_packages_importable', 'tmux_working', 'hidden_tests_absent'))
        row['phase'] = 'native_checks_completed'
        record_path = env.native_image_cache / (name + '.json')
        if record_path.exists():
            record = json.loads(record_path.read_text())
            record.update(native_task_canary_passed=row['passed'], fixtures_present=row['fixtures_present'],
                          task_environment_ready=row['passed'], native_task_canary=str(paths.trial_dir),
                          actual_resource_profile=row['actual_resources'], kernel_limit_evidence=row['cgroup_evidence'])
            if retry_original_setup or retry_original_base:
                record['source'] = ('Original native Dockerfile image plus unmodified public base-only dependency replay, unchanged public fixtures, and standard native agent preparation' if retry_original_base else 'Original native Dockerfile image plus unmodified fixed-seed public setup replay and standard native agent preparation')
                record['source_replay_evidence'] = str(paths.trial_dir / 'original_public_setup_retry.stdout')
            if env.native_original_prefix_stage:
                record['source'] = 'Exact original native common-base prefix plus unchanged original COPY/public-post suffix, unmodified original base-only package repair and standard native preparation'
                record['native_original_prefix_stage'] = row['build']['native_original_prefix_stage']
                record['original_Dockerfile_bytes'] = str(paths.trial_dir / 'original_Dockerfile.bytes')
                record['full_original_dockerfile_verbatim_built'] = False
            record['native_preparation_manifest'] = str(ROOT / 'artifacts' / ('tmax_training_environment_probe' + ('_' + run_label if run_label else '') + '_20261011.json'))
            if row.get('frozen_protocol_split') == 'heldout':
                record.update(frozen_protocol_split='heldout', heldout_actors_or_labels_run_in_preparation=False,
                              heldout_actor_evaluation_requires_frozen_fitted_head_and_separate_protocol=True)
            if preparation_image_record:
                record['source'] = 'Exact exported original native Dockerfile image plus standard native preparation; no public script replay or rebuild'
                record['original_cold_image_record'] = str(preparation_image_record)
            if name in COMMON_BASE_TASKS:
                record['declared_public_python_dependencies_complete'] = row['original_post_install_packages_importable']
            record_path.write_text(json.dumps(record, indent=2) + '\n')
            row['build']['native_cache_export_before_canary'] = row['build'].get('native_cache_export')
            row['build']['native_cache_export'] = record
    except BaseException as error:
        row.update(phase='error', passed=False, error=f'{type(error).__name__}: {error}')
        if hasattr(env, 'build_report'):
            row['build'] = env.build_report
        if env._container_name is not None and env._session is not None:
            # Preserve actual preparation progress even when original scripts
            # silently exit zero after a package/fixture failure. This image
            # is strictly preparation-only and cannot satisfy the actor gate.
            try:
                from scripts.cache_tmax_native_training_images import export_native_image
                await env.exec('rm -rf /tmp/tmax-public-wheels /tmp/tmax-public-wheels.tar /tmp/tmax-original-public-post-install.sh /tmp/tmax-original-public-base-install.sh', cwd='/', timeout_sec=30)
                image = env._resolve_image()
                committed = await env._vm_exec('sudo docker commit --pause=true ' + shlex.quote(env._container_name) + ' ' + shlex.quote(image), timeout_sec=600)
                if committed.return_code:
                    raise RuntimeError('Prepared failure container commit failed')
                failed_cache = ROOT / 'artifacts' / ('tmax_native_prepared_failure_cache_' + (run_label or 'original') + '_20261011')
                failed_record = await export_native_image(env, image, failed_cache)
                failed_record.update(phase='exported_not_task_usable', native_task_canary_passed=False,
                    fixtures_present=False, task_environment_ready=False,
                    source='Actual native prepared container after setup/canary failure; explicit preparation import only',
                    preparation_error=row['error'], source_run_label=run_label)
                (failed_cache / (name + '.json')).write_text(json.dumps(failed_record, indent=2) + '\n')
                row['prepared_failure_cache'] = failed_record
            except Exception as cache_error:
                row['prepared_failure_export_error'] = f'{type(cache_error).__name__}: {cache_error}'
    finally:
        save()
        try:
            await env.stop(delete=True)
            row['cleanup_complete'] = True
        except Exception as error:
            row['cleanup_error'] = f'{type(error).__name__}: {error}'
        row['ended_at'] = utc()
        row['elapsed_sec'] = time.monotonic() - started
        save()
        print('TMAX_NATIVE_RESULT', name, json.dumps(row), flush=True)


async def main(names, run_label='', retry_original_setup=False, selected_wheel_manifest=None, retry_original_base=False, preparation_image_record=None):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in PROXY_NAMES:
        os.environ.pop(key, None)
    logger.remove()
    logger.disable('agentbay')
    frozen_splits = {}
    if TASK_ROOT.name == 'tmax_executable_cohort16_tasks_20261011':
        protocol = json.loads((ROOT / 'artifacts/paired_training_cohort16_initial_head_barrier_protocol_20261011.json').read_text())
        frozen_splits = {r['task']: r['split'] for r in protocol['rows']}
        if not set(names) <= set(frozen_splits):
            raise ValueError('Preparation task is outside the frozen cohort16')
    manifest = {'started_at': utc(), 'pid': os.getpid(), 'phase': 'running', 'tasks': {},
                'source': str(ROOT / 'artifacts' / ('tmax_executable_cohort16_source_20261011.json' if TASK_ROOT.name == 'tmax_executable_cohort16_tasks_20261011' else 'tmax_executable_training_source_20261011.json')),
                'task_root': str(TASK_ROOT),
                'model_calls': 0, 'benchmark_accuracy_claim': False,
                'selection': 'Frozen ' + '/'.join(sorted({frozen_splits[n] for n in names})) + ' groups from predeclared cohort16 protocol; no rewards examined' if frozen_splits else 'Previously declared alphabetic first three; no rewards examined',
                'frozen_splits': {n: frozen_splits[n] for n in names} if frozen_splits else {},
                'heldout_actor_gate': 'Closed: only source environment preparation; a frozen fitted head and separate evaluation protocol are required' if any(frozen_splits.get(n) == 'heldout' for n in names) else None,
                'resource_enforcement': 'Docker --cpus and --memory at creation, inspected after startup'}
    output = ROOT / 'artifacts' / ('tmax_training_environment_probe' + ('_' + run_label if run_label else '') + '_20261011.json')
    def save():
        output.write_text(json.dumps(manifest, indent=2) + '\n')
    save()
    await asyncio.gather(*(probe(name, manifest, save, run_label, retry_original_setup, selected_wheel_manifest, retry_original_base, preparation_image_record) for name in names))
    manifest.update(phase='finished', ended_at=utc())
    save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', action='append')
    parser.add_argument('--run-label', default='')
    parser.add_argument('--retry-original-public-setup', action='store_true')
    parser.add_argument('--retry-original-public-base', action='store_true')
    parser.add_argument('--public-setup-wheel-manifest')
    parser.add_argument('--preparation-image-record')
    parser.add_argument('--task-root', type=Path)
    parser.add_argument('--native-cache-directory', type=Path)
    parser.add_argument('--native-build-cache-record', type=Path)
    parser.add_argument('--native-original-prefix-stage', action='store_true')
    parser.add_argument('--preserve-original-public-helper-transport', action='store_true',
                        help='Explicit unvalidated helper transport experiment; original source files/specs stay unchanged')
    parser.add_argument('--preserve-prepared-image', action='store_true')
    args = parser.parse_args()
    if args.task_root:
        TASK_ROOT = args.task_root
    if args.native_cache_directory:
        RUN_OVERRIDES['native_image_cache'] = args.native_cache_directory
    if args.native_build_cache_record:
        RUN_OVERRIDES['native_build_cache_record'] = args.native_build_cache_record
    if args.native_original_prefix_stage:
        if not args.native_build_cache_record:
            parser.error('Original prefix stage reuse requires its audited archive record')
        RUN_OVERRIDES['native_original_prefix_stage'] = True
    if args.preserve_original_public_helper_transport:
        if not args.native_original_prefix_stage:
            parser.error('Original helper transport experiment requires an audited original prefix stage')
        RUN_OVERRIDES['preserve_original_public_helper_transport'] = True
    if args.preserve_prepared_image:
        RUN_OVERRIDES['preserve_prepared_image'] = True
    names = args.task or json.loads((ROOT / 'artifacts/tmax_executable_training_source_20261011.json').read_text())['candidate_names']
    if args.retry_original_public_setup and args.retry_original_public_base:
        parser.error('Choose one original public setup replay mode')
    if args.preparation_image_record and (len(names) != 1 or args.retry_original_public_setup or args.retry_original_public_base):
        parser.error('An explicit original preparation image requires exactly one task and no script replay')
    asyncio.run(main(names, args.run_label, args.retry_original_public_setup, args.public_setup_wheel_manifest, args.retry_original_public_base, args.preparation_image_record))
