"""Meaningful zero-API fixture probe for the new pinned partial recovery."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from scripts import probe_tmax_next8_helvetica_partial_recovery_round27 as m

async def run_case(change_package=False,change_oracle=False):
    record=json.loads(m.FAILED_RECORD.read_text())
    baseline=Path(record['package_version_inventory']).read_text()
    font_evidence=json.loads((m.OLD/'font_dependency_review/actual_retained_font_evidence.json').read_text())
    exports=[];calls=[]
    async def no_native_setup(self):pass
    async def fake_export(env,image,cache):exports.append(image);return dict(phase='synthetic_export_no_RPC')
    class Fixture(m.OriginalHelveticaPartialRecovery):
        async def _vm_exec(self,command,*,timeout_sec=120):
            calls.append(('vm',command))
            if command.startswith('sudo docker inspect'):return SimpleNamespace(return_code=0,stdout=json.dumps(dict(Memory=2048*1024*1024,NanoCpus=1_000_000_000)),stderr='')
            if command.startswith('sudo docker commit'):return SimpleNamespace(return_code=0,stdout='fixture',stderr='')
            raise AssertionError('Unexpected fixture VM command')
        async def exec(self,command,**kwargs):
            calls.append(('container',command))
            if command==m.INVENTORY:
                text=baseline
                if self.installed:
                    text+='\nfonts-urw-base35=20200910-1\n'
                    if change_package:
                        pip,dpkg=m.inventory_parts(text)
                        first=next(iter(dpkg));dpkg[first]='changed-version'
                        text='\n'.join(pip)+'\nDPKG_PACKAGE_VERSIONS\n'+'\n'.join(k+'='+v for k,v in dpkg.items())+'\n'
                return SimpleNamespace(return_code=0,stdout=text,stderr='')
            if 'dpkg -i ' in command:self.installed=True
            elif command.startswith('convert -list font'):return SimpleNamespace(return_code=0,stdout='Font: Helvetica\n',stderr='')
            elif 'bash /tmp/tmax-exact-original-image-lines.sh' in command:
                assert self.remote['/tmp/tmax-exact-original-image-lines.sh']==m.original_lines()[1]
                self.rendered=True
                if change_oracle:self.remote['/app/oracle_bin']=b'changed synthetic oracle'
            elif command.startswith('python3 -c '):return SimpleNamespace(return_code=0,stdout='{"valid_original_equation_image":true,"mode":"644"}',stderr='')
            elif not command.startswith('rm -f '):raise AssertionError('Unexpected fixture container command')
            return SimpleNamespace(return_code=0,stdout='',stderr='')
        async def upload_file(self,source,target):self.remote[target]=Path(source).read_bytes()
        async def download_file(self,source,target):Path(target).write_bytes(self.remote[source])
        def _resolve_image(self):return 'tmax-public-original:'+m.TASK_NAME
    with tempfile.TemporaryDirectory() as directory:
        env=object.__new__(Fixture)
        env.environment_dir=m.ENV_SOURCE;env.retry_original_public_base=False;env.retry_original_public_setup=False;env.preserve_prepared_image=False
        env._session=SimpleNamespace(session_id='synthetic-no-VM');env._container_name='synthetic';env.trial_paths=SimpleNamespace(trial_dir=Path(directory));env.build_report={};env.native_image_cache=Path(directory)/'cache'
        env.installed=False;env.rendered=False
        env.remote={'/app/oracle_bin':b'synthetic existing oracle bytes','/app/fixtures/image.png':(m.ENV_SOURCE/'_fixtures/app/fixtures/image.png').read_bytes()}
        for path in m.PROTECTED[2:]:env.remote[path]=font_evidence['configs'][path.lstrip('/')].encode()
        error=None
        with patch.object(m.prep.PublicDockerfileAgentBayEnvironment,'_after_container_started',no_native_setup),patch.object(m,'export_native_image',fake_export):
            try:await env._after_container_started()
            except RuntimeError as e:error=str(e)
        if change_package:
            assert error=='Dependency recovery changed existing package versions' and not env.rendered and not exports
        elif change_oracle:
            assert error=='Original oracle, image fixture, or ImageMagick typemap changed' and env.rendered and not exports
        else:
            assert error is None and env.rendered and len(exports)==1
            evidence=env.build_report['Helvetica_partial_recovery']
            assert evidence['existing_packages_preserved'] and evidence['protected_public_bytes_preserved']
            assert not evidence['full_post_replay'] and not evidence['base_replay']
        assert not any('apt-get' in command or 'pip3 install' in command for kind,command in calls)
        return dict(case='reject_existing_package_change' if change_package else 'reject_existing_oracle_change' if change_oracle else 'preserve_state_and_execute_only_exact_two_lines',passed=True,rendered_synthetic=env.rendered,synthetic_exports=len(exports),VM_calls=0,SDK_calls=0,actor_calls=0,model_calls=0,verifier_calls=0)

async def main():
    rows=[await run_case(),await run_case(change_package=True),await run_case(change_oracle=True)]
    captured=[]
    async def fake_parent_exec(self,command,*,timeout_sec=120):captured.append(command);return SimpleNamespace(return_code=0)
    env=object.__new__(m.OriginalHelveticaPartialRecovery)
    with patch.object(m.prep.PublicDockerfileAgentBayEnvironment,'_vm_exec',fake_parent_exec):
        await env._vm_exec('sudo docker run --rm --network none --entrypoint sh fixture -c inventory')
    assert '--cpus 1 --memory 2048m --entrypoint sh' in captured[0]
    rows.append(dict(case='export_inventory_helper_same_CPU_memory_caps',passed=True,VM_calls=0,SDK_calls=0))
    result=dict(at=m.utc(),scope='Offline fixture control flow only: real rendering and native VM/SDK cleanup not executed',cases=rows,passed=all(r['passed'] for r in rows),VM_calls=0,SDK_calls=0,actor_calls=0,model_calls=0,verifier_calls=0)
    (m.OUT/'offline_control_probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print('4 meaningful offline control probes PASS; native VM0/SDK0/model0/actor0/verifier0')

if __name__=='__main__':asyncio.run(main())
