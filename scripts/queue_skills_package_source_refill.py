"""One refill after a specific package-source repair; preserve the SkillsBench actor."""
import json
import os
from pathlib import Path
import signal
from datetime import datetime,timezone

from harbor.models.job.config import JobConfig
from scripts.run_v83_skillsbench import ROOT,MANIFEST,save
from scripts.run_tb21_v79_sampling import alive
from scripts.analyze_v68_results import result_metadata

ADDITION=ROOT/'artifacts/skills_bike_package_refill_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(refill=str(ADDITION),status='already_recorded')));return
    assert '1 passed' in (ROOT/'logs/agentbay_package_index_tests_20261011.log').read_text()
    m=json.loads(MANIFEST.read_text());cell=next(c for c in m['cells'] if c['task']=='bike-rebalance')
    assert not alive(cell.get('pid'))
    result=max((result_metadata(p) for p in Path(cell['job']).glob('*/result.json')),
        key=lambda r:r['finished_at'] or '')
    error=result['exception'] or {}
    assert error.get('exception_type')=='AgentBayImagePreflightError'
    assert "Package 'tmux' has no installation candidate" in error.get('exception_message','')
    cfg=json.loads(Path(cell['config']).read_text());old={k:cell[k] for k in ['config','job','log','pid']};old['result']=result
    assert cfg['agents'][0]['kwargs']['llm_kwargs']['max_tokens']==65536
    name=cfg['job_name']+'-package-source-refill1';cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
    JobConfig.model_validate(cfg);path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
    if alive(m.get('scheduler_pid'),b'scripts.run_v83_skillsbench'):
        os.kill(m['scheduler_pid'],signal.SIGTERM)
    m=json.loads(MANIFEST.read_text());cell=next(c for c in m['cells'] if c['task']=='bike-rebalance')
    cell.setdefault('previous_infrastructure_attempts',[]).append(old)
    cell.update(config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
        pid=None,status='prepared',package_source_refill_once=True,
        package_source_refill_reason='Historical USTC source normalization and installable-candidate index check repaired before agent start.')
    m['cells']=[cell]+[c for c in m['cells'] if c['task']!='bike-rebalance'];save(m)
    out=dict(at=datetime.now(timezone.utc).isoformat(),task=cell['task'],previous=old,refill=cell,
        fix='Normalize historical mirrors.ustc.edu.cn sources to the existing Aliyun mirror; '
            'reject missing tmux/asciinema install candidates before attempting package installation.',
        actor_source_snapshot=m['source_snapshot'],agent_changed=False,agent_or_verifier_timeouts_changed=False,
        response_cap=65536,total_task_cap_changed=False,
        evidence='Failed VM already released; actual apt-update log could not be retrieved. '
            'Historical adapted Dockerfile contains USTC, old runtime rewrite omitted it. '
            'Local shell regression verifies both legacy/deb822 normalization and empty-index rejection. '
            'Live repaired package setup is not yet verified; this one bounded refill supplies that evidence.',
        no_scored_task_rerun=True)
    ADDITION.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(refill=str(ADDITION),task=cell['task'])))


if __name__=='__main__':
    main()
