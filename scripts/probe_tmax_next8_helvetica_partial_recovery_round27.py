"""Pinned original-Helvetica dependency recovery; launch needs root review.

Default performs local preparation only. Explicit --launch-reviewed imports
one failed public image and executes precisely two original deterministic
post lines. No actor, model, official verifier, or task-post replay.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from scripts import probe_tmax_training_environment as prep
from scripts.cache_tmax_native_training_images import export_native_image

ROOT = Path('/cpfs01/pnx/power_agent')
TASK_NAME = 'task_000009_8e53cc34'
TASK_ROOT = ROOT/'data/tmax_independent_next8_tasks_round27_20261012'
ENV_SOURCE = TASK_ROOT/TASK_NAME/'environment'
OUT = ROOT/'artifacts/tmax_next8_helvetica_partial_recovery_round27_20261012'
CACHE = OUT/'recovered_native_cache'
OLD = ROOT/'artifacts/tmax_next8_native_preparation_once_round27_20261012'
FAILED_RECORD = ROOT/'artifacts/tmax_native_prepared_failure_cache_round27_next8_8e53cc34_20261011'/f'{TASK_NAME}.json'
DEB = OLD/'font_dependency_review/ubuntu_jammy_fonts_urw_base35_all.deb'
REGISTRY = ROOT/'artifacts/tmax_next8_native_preparation_review_round27_20261012/reviewed_public_registry_plan.json'
LABEL = 'round27_next8_8e53_helvetica_partial'
MANIFEST = ROOT/'artifacts'/f'tmax_training_environment_probe_{LABEL}_20261011.json'
INVENTORY = "python3 -m pip freeze; printf '\\nDPKG_PACKAGE_VERSIONS\\n'; dpkg-query -W -f='${Package}=${Version}\\n'"
PROTECTED = ['/app/oracle_bin','/app/fixtures/image.png','/etc/ImageMagick-6/type.xml','/etc/ImageMagick-6/type-ghostscript.xml','/etc/ImageMagick-6/type-urw-base35.xml']


def utc():
    return datetime.now(timezone.utc).isoformat()


def original_lines():
    lines=(ENV_SOURCE/'post_install.sh').read_bytes().splitlines(keepends=True)
    selected=[(i+1,line) for i,line in enumerate(lines) if line.lstrip().startswith(b'convert ') or line.strip()==b'chmod 644 /app/equation_def.png']
    if len(selected)!=2 or not selected[0][1].lstrip().startswith(b'convert ') or selected[1][1].strip()!=b'chmod 644 /app/equation_def.png':
        raise RuntimeError('Original two-line recovery program is not the reviewed program')
    return selected,b''.join(line for _,line in selected)


def inventory_parts(text):
    pip,sep,dpkg=text.partition('\nDPKG_PACKAGE_VERSIONS\n')
    if not sep:raise RuntimeError('Package inventory delimiter missing')
    return sorted(line for line in pip.splitlines() if line.strip()),dict(line.split('=',1) for line in dpkg.splitlines() if '=' in line)


def prepare_only():
    OUT.mkdir(exist_ok=True)
    lines,program=original_lines()
    task=Task(TASK_ROOT/TASK_NAME)
    if (float(task.config.environment.cpus),int(task.config.environment.memory_mb),task.config.agent.timeout_sec,task.config.verifier.timeout_sec)!=(1.,2048,600.,120.):
        raise RuntimeError('Original resource/time profile differs from reviewed task')
    fields=subprocess.check_output(['dpkg-deb','-f',str(DEB),'Package','Version','Architecture'],text=True)
    if fields!='Package: fonts-urw-base35\nVersion: 20200910-1\nArchitecture: all\n':
        raise RuntimeError('Reviewed font package metadata differs')
    failed=json.loads(FAILED_RECORD.read_text())
    if failed['phase']!='exported_not_task_usable' or failed['image']!='tmax-public-original:'+TASK_NAME:
        raise RuntimeError('Retained failed original image record differs')
    if Path(failed['archive']).stat().st_size!=failed['archive_bytes'] or failed['inventory_return_code']!=0:
        raise RuntimeError('Retained archive/package inventory incomplete')
    checkpoint=OUT/'source_checkpoint';checkpoint.mkdir(exist_ok=True)
    entries=[]
    paths=[Path(__file__).resolve(),ROOT/'scripts/probe_tmax_training_environment.py',ROOT/'scripts/cache_tmax_native_training_images.py',ROOT/'power_agent/rotating_mirror_environment.py',Path('/cpfs01/pnx/terminal-bench-2-1/pnx/agentbay_env.py'),REGISTRY,FAILED_RECORD,Path(failed['package_version_inventory']),DEB,OLD/'font_dependency_review/original_Helvetica_dependency_recovery_review.json']
    paths += sorted(p for p in ENV_SOURCE.rglob('*') if p.is_file())
    paths += [TASK_ROOT/TASK_NAME/'task.toml',ROOT/'artifacts/tmax_independent_next8_source_round27_20261012.json']
    for i,path in enumerate(paths):
        target=checkpoint/(str(i)+'_'+path.name)
        if target.exists() and target.read_bytes()!=path.read_bytes():raise RuntimeError('Prepared source checkpoint changed; review again')
        if not target.exists():shutil.copyfile(path,target)
        entries.append(dict(source=str(path),frozen=str(target),bytes=path.stat().st_size))
    (OUT/'exact_original_convert_and_chmod.sh').write_bytes(program)
    plan=dict(at=utc(),phase='prepared_not_launched',task=TASK_NAME,actor_calls=0,model_calls=0,verifier_calls=0,VM_calls=0,
        original_source_unchanged=True,partial_deterministic_post_recovery=True,full_post_replay=False,base_replay=False,
        exact_original_line_numbers=[i for i,_ in lines],exact_original_program=str(OUT/'exact_original_convert_and_chmod.sh'),
        package='fonts-urw-base35',version='20200910-1',package_local=str(DEB),
        failed_image_record=str(FAILED_RECORD),original_failed_costs_preserved=True,
        declared_resources=dict(cpus=1,memory_mb=2048),original_actor_seconds=600,original_verifier_seconds=120,
        protected_public_paths=PROTECTED,package_version_law='All prior pip and dpkg versions preserved; exactly fonts-urw-base3520200910-1 added',
        native_helper_reuse='Original native ready-marker/helper check remains; compare live versions with retained failed image before font install',
        resource_law='Original main container CPU1/mem2048 plus same caps on exporter temporary package-inventory container',
        cleanup_law='Existing probe finally invokes native stop(delete=True), which checks SDK deletion success; task-ready also requires cleanup_complete',
        source_gate='Closed: no successful sourceNCE or K1 validation; environment preparation only',
        no_font_config_or_raster_flags_changed=True,no_unavailable_original_raster_identity_claim=True,
        untouched_unseeded_tasks=['task_000010_e7b016b0','task_000012_58fdcccc'],no_autoretry_or_resume=True,
        source_checkpoint=entries,review_required_before_VM=True,
        future_command=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-m','scripts.probe_tmax_next8_helvetica_partial_recovery_round27','--launch-reviewed'])
    (OUT/'prepared_source_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    shutil.copyfile(OUT/'prepared_source_plan.json',OUT/'prepared_source_plan.frozen.json')
    return plan


class OriginalHelveticaPartialRecovery(prep.PublicDockerfileAgentBayEnvironment):
    async def _vm_exec(self,command,*,timeout_sec=120):
        # The existing cache helper's read-only inventory uses a temporary
        # container. Keep that real helper container under the same caps.
        prefix='sudo docker run --rm --network none --entrypoint sh '
        if command.startswith(prefix):
            command=command.replace(prefix,'sudo docker run --rm --network none --cpus 1 --memory 2048m --entrypoint sh ',1)
        return await super()._vm_exec(command,timeout_sec=timeout_sec)

    async def _after_container_started(self):
        if self.environment_dir.resolve()!=ENV_SOURCE.resolve() or self.retry_original_public_base or self.retry_original_public_setup or self.preserve_prepared_image:
            raise RuntimeError('Recovery is pinned to this original task and no full/base replay')
        await super()._after_container_started()
        self._write_preparation_progress('checking_original_failed_state_before_font_recovery')
        evidence=dict(started_at=utc(),vm_session=self._session.session_id,partial_deterministic_post_recovery=True,
            full_post_replay=False,base_replay=False,no_font_config_or_raster_flags_changed=True)
        self.build_report['Helvetica_partial_recovery']=evidence
        def save():
            (self.trial_paths.trial_dir/'Helvetica_partial_recovery.json').write_text(json.dumps(evidence,indent=2)+'\n')
        save()
        resource=await self._vm_exec('sudo docker inspect --format '+shlex.quote('{{json .HostConfig}}')+' '+shlex.quote(self._container_name),timeout_sec=30)
        cfg=json.loads(resource.stdout)
        evidence['actual_resource_profile']={k:cfg.get(k) for k in ['Memory','NanoCpus','MemorySwap','CpuQuota','CpuPeriod']}
        if resource.return_code or cfg['Memory']!=2048*1024*1024 or cfg['NanoCpus']!=1_000_000_000:
            raise RuntimeError('Original recovery container caps not enforced')
        before=await self.exec(INVENTORY,cwd='/',timeout_sec=120)
        if before.return_code:raise RuntimeError('Initial live package inventory failed')
        failed=json.loads(FAILED_RECORD.read_text())
        expected=inventory_parts(Path(failed['package_version_inventory']).read_text())
        prior=inventory_parts(before.stdout)
        if prior!=expected:raise RuntimeError('Native helpers changed the retained original package versions')
        (self.trial_paths.trial_dir/'package_versions_before.txt').write_text(before.stdout)
        for i,path in enumerate(PROTECTED):await self.download_file(path,self.trial_paths.trial_dir/f'protected_{i}_before')
        original_fixture=(ENV_SOURCE/'_fixtures/app/fixtures/image.png').read_bytes()
        if (self.trial_paths.trial_dir/'protected_1_before').read_bytes()!=original_fixture:
            raise RuntimeError('Original source image fixture differs')
        await self.upload_file(DEB,'/tmp/tmax-original-Helvetica-fonts.deb')
        self._write_preparation_progress('installing_exact_original_Helvetica_font_dependency')
        installed=await self.exec('unset '+' '.join(prep.PROXY_NAMES)+'; dpkg -i /tmp/tmax-original-Helvetica-fonts.deb',cwd='/',user='root',timeout_sec=120)
        (self.trial_paths.trial_dir/'font_dependency_install.stdout').write_text(installed.stdout or '')
        (self.trial_paths.trial_dir/'font_dependency_install.stderr').write_text(installed.stderr or '')
        evidence['font_install_return_code']=installed.return_code;save()
        if installed.return_code:raise RuntimeError('Exact original font dependency installation failed')
        after=await self.exec(INVENTORY,cwd='/',timeout_sec=120)
        if after.return_code:raise RuntimeError('Post-font package inventory failed')
        current=inventory_parts(after.stdout)
        expected_dpkg=dict(prior[1]);expected_dpkg['fonts-urw-base35']='20200910-1'
        if current!=(prior[0],expected_dpkg):raise RuntimeError('Dependency recovery changed existing package versions')
        (self.trial_paths.trial_dir/'package_versions_after.txt').write_text(after.stdout)
        evidence['existing_packages_preserved']=True
        fonts=await self.exec("convert -list font; test -s /usr/share/fonts/type1/urw-base35/NimbusSans-Regular.afm && test -s /usr/share/fonts/type1/urw-base35/NimbusSans-Regular.t1",cwd='/',timeout_sec=30)
        (self.trial_paths.trial_dir/'original_font_list.stdout').write_text(fonts.stdout or '')
        if fonts.return_code or 'Font: Helvetica' not in fonts.stdout:raise RuntimeError('Original default Helvetica mapping still unavailable')
        _,program=original_lines()
        local=self.trial_paths.trial_dir/'exact_original_convert_and_chmod.sh';local.write_bytes(program)
        await self.upload_file(local,'/tmp/tmax-exact-original-image-lines.sh')
        self._write_preparation_progress('running_exact_original_convert_and_chmod_only')
        rendered=await self.exec('unset '+' '.join(prep.PROXY_NAMES)+'; bash /tmp/tmax-exact-original-image-lines.sh',cwd='/',user='root',timeout_sec=120)
        (self.trial_paths.trial_dir/'original_partial_image_recovery.stdout').write_text(rendered.stdout or '')
        (self.trial_paths.trial_dir/'original_partial_image_recovery.stderr').write_text(rendered.stderr or '')
        evidence['exact_convert_and_chmod_return_code']=rendered.return_code;save()
        if rendered.return_code:raise RuntimeError('Original convert/chmod lines failed')
        for i,path in enumerate(PROTECTED):
            await self.download_file(path,self.trial_paths.trial_dir/f'protected_{i}_after')
            if (self.trial_paths.trial_dir/f'protected_{i}_before').read_bytes()!=(self.trial_paths.trial_dir/f'protected_{i}_after').read_bytes():
                raise RuntimeError('Original oracle, image fixture, or ImageMagick typemap changed')
        evidence['protected_public_bytes_preserved']=True
        image_check=await self.exec("python3 -c "+shlex.quote("from PIL import Image;from pathlib import Path;import json;im=Image.open('/app/equation_def.png');im.verify();assert Path('/app/equation_def.png').stat().st_mode&0o777==0o644;print(json.dumps(dict(valid_original_equation_image=True,mode='644')))") ,cwd='/',timeout_sec=30)
        evidence['original_image_canary']=dict(return_code=image_check.return_code,stdout=image_check.stdout,stderr=image_check.stderr);save()
        if image_check.return_code:raise RuntimeError('Original equation image canary failed')
        removed=await self.exec('rm -f /tmp/tmax-original-Helvetica-fonts.deb /tmp/tmax-exact-original-image-lines.sh',cwd='/',timeout_sec=30)
        if removed.return_code:raise RuntimeError('Recovery staging cleanup failed')
        self._write_preparation_progress('exporting_original_partial_font_recovered_image')
        image=self._resolve_image()
        committed=await self._vm_exec('sudo docker commit --pause=true '+shlex.quote(self._container_name)+' '+shlex.quote(image),timeout_sec=600)
        if committed.return_code:raise RuntimeError('Recovered original image commit failed')
        self.build_report['native_cache_export']=await export_native_image(self,image,self.native_image_cache)
        evidence.update(ended_at=utc(),exact_original_program_bytes=program.decode(),no_original_successful_raster_identity_claim=True);save()


async def launch_reviewed():
    if not (OUT/'prepared_source_plan.json').exists():raise RuntimeError('Prepare and root-review the concrete source plan before launch')
    if (OUT/'prepared_source_plan.json').read_bytes()!=(OUT/'prepared_source_plan.frozen.json').read_bytes():raise RuntimeError('Reviewed source plan changed')
    plan=json.loads((OUT/'prepared_source_plan.json').read_text())
    for item in plan['source_checkpoint']:
        if Path(item['source']).read_bytes()!=Path(item['frozen']).read_bytes():raise RuntimeError('Reviewed source checkpoint changed')
    _,program=original_lines()
    if program!=(OUT/'exact_original_convert_and_chmod.sh').read_bytes():raise RuntimeError('Original selected lines changed')
    with (OUT/'launch_once.json').open('x') as handle:
        json.dump(dict(at=utc(),pid=os.getpid(),once=True,maximum_new_VM=1,actor_calls=0,model_calls=0,verifier_calls=0),handle,indent=2)
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in prep.PROXY_NAMES:os.environ.pop(key,None)
    logger.remove();logger.disable('agentbay')
    registry=json.loads(REGISTRY.read_text())
    prep.COMMON_BASE_TASKS.add(TASK_NAME);prep.FIXTURE_COMMANDS[TASK_NAME]=registry['FIXTURE_COMMANDS_additions'][TASK_NAME]
    prep.TASK_ROOT=TASK_ROOT
    prep.RUN_OVERRIDES.clear();prep.RUN_OVERRIDES.update(native_image_cache=CACHE,warm_start_original_image=FAILED_RECORD,preserve_prepared_image=False)
    prep.PublicDockerfileAgentBayEnvironment=OriginalHelveticaPartialRecovery
    if MANIFEST.exists():raise RuntimeError('Recovery receipt already exists; no automatic replay')
    original={str(p.relative_to(ENV_SOURCE)):p.read_bytes() for p in ENV_SOURCE.rglob('*') if p.is_file()}
    manifest=dict(started_at=utc(),pid=os.getpid(),phase='running',tasks={},source=str(ROOT/'artifacts/tmax_independent_next8_source_round27_20261012.json'),
        frozen_splits={TASK_NAME:'independent_next8_validation'},partial_deterministic_post_recovery=True,full_post_replay=False,
        original_failed_attempt_report=str(OLD/'image_font_failure_readback.json'),original_failed_fees_preserved=True,
        fit_allowed=False,actor_admitted=False,actor_calls=0,model_calls=0,verifier_calls=0,hidden_tests_or_rewards_read=False,source_gate=plan['source_gate'],dollars=None)
    def save():MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
    save();started=time.monotonic()
    await prep.probe(TASK_NAME,manifest,save,LABEL,False,None,False,None)
    actual=manifest['tasks'][TASK_NAME]
    unchanged=original=={str(p.relative_to(ENV_SOURCE)):p.read_bytes() for p in ENV_SOURCE.rglob('*') if p.is_file()}
    ready=bool(actual.get('passed') and actual.get('cleanup_complete') and unchanged)
    actual.update(original_source_bytes_unchanged=unchanged,preparation_complete_including_cleanup=ready)
    record=CACHE/(TASK_NAME+'.json')
    if record.exists():
        cache=json.loads(record.read_text());cache.update(source='Retained failed original task image plus exact original Helvetica package dependency and byte-equal convert/chmod partial deterministic post recovery',
            additional_public_dependency=dict(package='fonts-urw-base35',version='20200910-1'),partial_deterministic_post_recovery=True,full_post_replay=False,base_replay=False,
            original_source_bytes_unchanged=unchanged,native_task_canary_passed=ready,task_environment_ready=ready,declared_public_python_dependencies_complete=ready,
            preparation_cleanup_complete=bool(actual.get('cleanup_complete')),actor_admitted=False,fit_allowed=False,source_receipt=manifest['source'],native_preparation_manifest=str(MANIFEST))
        record.write_text(json.dumps(cache,indent=2)+'\n')
    manifest.update(phase='finished',ended_at=utc(),elapsed_seconds=time.monotonic()-started,ready=ready);save()
    (OUT/'actual_readback.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch-reviewed',action='store_true');args=parser.parse_args()
    if args.launch_reviewed:asyncio.run(launch_reviewed())
    else:
        prepare_only();print('Pinned partial recovery prepared; VM0/actor0/model0/verifier0; root review required before launch',flush=True)
