"""Public original archive preparation proof for the observed lab TLS failure."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request

from scripts.prepare_skills_public_image_archive import prepare_archive

ROOT=Path('/cpfs01/pnx/power_agent')
TARGET=ROOT/'artifacts/skills_lab_public_archive_retry_proof_20261012.json'


def main():
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key,None)
    report=dict(at=datetime.now(timezone.utc).isoformat(),phase='direct_public_registry_probe',
                actor_calls=0,model_calls=0,VM_calls=0,proxy_env_unset=True,
                original_image='ghcr.io/pnx2003/skillsbench:lab-unit-harmonization-v1.1')
    def save():TARGET.write_text(json.dumps(report,indent=2)+'\n')
    save();proxy=None
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        scope=urllib.parse.urlencode(dict(service='ghcr.io',scope='repository:pnx2003/skillsbench:pull'))
        with opener.open('https://ghcr.io/token?'+scope,timeout=8) as response:
            assert 'token' in json.load(response)
        report['direct_public_registry_succeeded']=True
    except Exception as error:
        report['direct_public_registry_succeeded']=False
        report['direct_failure_type']=type(error).__name__
        proxy='http://127.0.0.1:7897'
    report.update(phase='preparing_original_public_archive',explicit_proxy_fallback=proxy)
    save()
    try:
        archive=prepare_archive(report['original_image'],ROOT/'artifacts/skills_public_image_cache_20261011',proxy)
        assert archive['original_image_config_preserved'] and not archive['layer_content_modified']
        assert archive['platform']=='linux/amd64'
        report.update(phase='completed',passed=True,archive_record=archive,
                      original_native_transport_control=str(ROOT/'artifacts/skills_archive_environment_native_20261011.json'))
        save()
    except Exception as error:
        report.update(phase='failed',passed=False,error_type=type(error).__name__);save();raise
    print(json.dumps({k:v for k,v in report.items() if k!='archive_record'}))


if __name__=='__main__':main()
