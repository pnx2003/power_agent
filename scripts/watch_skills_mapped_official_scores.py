"""Observe live original mapped tasks; never modify or restart benchmark processes."""
from datetime import datetime,timezone
import json
import re
from pathlib import Path
import time
from scripts.run_tb21_v79_sampling import ROOT,alive

TARGET=ROOT/'artifacts/skills_mapped_first_official_score_20261011.json'
IMPORT='power_agent.skillsbench_verifier_mapped_environment:SkillsBenchVerifierMappedArchiveEnvironment'
MAPPED_IMPORTS={IMPORT,'power_agent.skillsbench_prepared_network_environment:SkillsBenchPreparedNetworkArchiveEnvironment',
                'power_agent.skillsbench_verifier_python_environment:SkillsBenchVerifierPythonArchiveEnvironment',
                'power_agent.skillsbench_lean_toolchain_environment:SkillsBenchLeanToolchainArchiveEnvironment',
                'power_agent.skillsbench_lean_installer_transport_environment:SkillsBenchLeanInstallerTransportArchiveEnvironment',
                'power_agent.skillsbench_suricata_dnf_environment:SkillsBenchSuricataDNFArchiveEnvironment',
                'power_agent.skillsbench_interactive_lifetime_environment:SkillsBenchInteractiveLifetimeArchiveEnvironment'}


def custom_official_evidence(task, verifier_dir, rewards, stdout):
    """Recognize retained original judges without inventing pytest counts."""
    if task == 'simpo-code-reproduction' and (
            'No solution found when resolving tool dependencies:' in stdout
            and 'torch==2.1.2+cpu' in stdout):
        return dict(completed=False, classification='verifier_dependency_resolution_invalid',
                    reason='Original uv dependency resolution failed before pytest ran.')
    if task != 'python-scala-translation':
        return None
    output = verifier_dir/'output.log'
    reward_file = verifier_dir/'reward.txt'
    if not output.exists() or not reward_file.exists():
        return None
    text = output.read_text(errors='replace')
    summary = re.search(r'EVALUATION SUMMARY\s*\n=+\s*\n'
                        r'Overall Score: (\d+)/25 \([\d.]+%\)\s*\n'
                        r'Status: ❌ NEEDS IMPROVEMENT\s*\n=+', text)
    # This original failure reached the judge's final summary and an actual
    # compiler diagnosed the submitted source. A setup download failure alone
    # or a skipped/unavailable compiler is not completed model-failure proof.
    compiler_error = re.search(r'Tokenizer\.scala:\d+:\d+: unclosed string literal', text)
    if (summary and compiler_error and '❌ Compilation failed' in text
            and reward_file.read_text().strip() == '0' and rewards.get('reward') == 0):
        return dict(completed=True, classification='official_tests_completed',
                    evidence=str(output),
                    summary=dict(evaluations=1, passed=0, failed=1,
                                 rubric_score=int(summary.group(1)), rubric_max=25,
                                 unit_tests_executed=False),
                    reason='Original standalone evaluator completed; submitted source has compiler-proven syntax errors. Original binary reward unchanged.')
    return None


def observe():
    manifest=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    live=[];completed=[]
    for cell in manifest['cells']:
        cfg=json.loads(Path(cell['config']).read_text())
        if cfg['environment']['import_path'] not in MAPPED_IMPORTS:continue
        if alive(cell.get('pid')):live.append(dict(task=cell['task'],host=cell['host'],pid=cell['pid']))
        for path in Path(cell['job']).glob('*/result.json'):
            result=json.loads(path.read_text());verifier=result.get('verifier_result')
            if verifier is None:continue
            stdout=path.parent/'verifier/test-stdout.txt';text=stdout.read_text(errors='replace') if stdout.exists() else ''
            missing='/verifier/' in text and ('file or directory not found:' in text or "can't open file" in text and 'No such file or directory' in text)
            ctrf=path.parent/'verifier/ctrf.json'
            summary=(json.loads(ctrf.read_text()).get('results') or {}).get('summary') if ctrf.exists() else None
            evidence='ctrf.json' if summary else None
            if summary is None:
                # The original protein-expression grader installs the CTRF
                # plugin but does not request a CTRF file. Its retained pytest
                # stdout contains the actual collected items and final result.
                collected_match=re.search(r'collected (\d+) items?',text)
                result_matches=list(re.finditer(r'^=+\s+(.+?)\s+in [\d.]+s\s*=+\s*$',text,re.MULTILINE))
                if collected_match and result_matches:
                    counts={name:int(count) for count,name in re.findall(
                        r'(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)',result_matches[-1].group(1))}
                    if sum(counts.values())==int(collected_match.group(1)) and counts:
                        summary=dict(tests=int(collected_match.group(1)),passed=counts.get('passed',0),
                                     failed=counts.get('failed',0),errors=counts.get('error',0)+counts.get('errors',0),
                                     skipped=counts.get('skipped',0))
                        evidence='original pytest collected count and final stdout summary'
            if summary is None:
                # Some original Skills tests are standalone Python, not pytest.
                match=re.search(r'Total tests:\s*(\d+)\s+Passed:\s*(\d+)\s+Failed:\s*(\d+)',text)
                if match:
                    tests,passed,failed=map(int,match.groups())
                    summary=dict(tests=tests,passed=passed,failed=failed)
                    evidence='original standalone test stdout summary'
            if summary is None and cell['task']=='debug-trl-grpo':
                # This original grader prints each weighted check and a final
                # REWARD, with no pytest/CTRF aggregate. Keep its graded reward.
                checks=re.findall(r'^\s+(PASS|FAIL): (test_\w+)(?:\s+--.*)?$',text,re.MULTILINE)
                if checks and '=== Anti-cheat checks ===' in text and re.search(r'^REWARD=[0-9.]+$',text,re.MULTILINE):
                    summary=dict(tests=len(checks),passed=sum(s=='PASS' for s,_ in checks),
                                 failed=sum(s=='FAIL' for s,_ in checks))
                    evidence='original weighted debug-trl-grpo named checks and final REWARD stdout'
            custom=custom_official_evidence(cell['task'],path.parent/'verifier',verifier['rewards'],text)
            if custom and custom.get('completed'):
                summary=custom['summary']
                evidence=custom['evidence']
            collected=(summary or {}).get('tests',0)
            # Observed original helper failures are separate from legitimate
            # failed output assertions/fixtures. Keep every raw reward intact.
            runtime_evidence=[line for line in text.splitlines() if re.search(r'UnboundLocalError:|ImportError:|ModuleNotFoundError:',line)]
            executed=(collected>0 or bool(custom and custom.get('completed'))) and not missing
            completed.append(dict(task=cell['task'],host=cell['host'],result=str(path),reward=verifier['rewards'],agent_execution=result.get('agent_execution'),actor_usage={k:(result.get('agent_result') or {}).get(k) for k in ['n_input_tokens','n_output_tokens','n_cache_tokens','cost_usd']},test_summary=summary,test_summary_evidence=evidence,tests_collected=collected,official_tests_executed=executed,official_score_without_observed_runtime_error=executed and not runtime_evidence,official_runtime_error_evidence=runtime_evidence,missing_official_test_path=missing,stdout_path=str(stdout),custom_official_evidence=custom))
    valid=[r for r in completed if r['official_score_without_observed_runtime_error']]
    return dict(at=datetime.now(timezone.utc).isoformat(),observer_only=True,live_jobs_modified=False,live_mapped_tasks=live,completed_mapped_scores=completed,valid_official_score_tasks=len(valid),valid_official_passes=sum(r['reward'].get('reward')==1 for r in valid),separate_original_saved_output_native_passes=1,separate_original_saved_output_native_total=1)


def main():
    deadline=time.monotonic()+1800
    while True:
        out=observe();TARGET.write_text(json.dumps(out,indent=2)+'\n')
        if out['valid_official_score_tasks'] or not out['live_mapped_tasks'] or time.monotonic()>=deadline:
            out['observer_finished_at']=datetime.now(timezone.utc).isoformat();out['observation_expired']=time.monotonic()>=deadline;TARGET.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True);return
        time.sleep(20)


if __name__=='__main__':main()
