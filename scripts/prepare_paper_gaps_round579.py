"""Register separate remote-now and local-after-primary paper-completion queues."""
import copy
import json
import os
from pathlib import Path
import shutil
import time

R = Path('/cpfs01/pnx/power_agent')
A = R/'artifacts'
D = A/'qwen35_paper_gaps_round579_20261112'
MAIN = A/'qwen35_latest_transfer_round578_20261112'
P = R/'paper/feedback_conditioned_sampling'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary=p.with_name(p.name+f'.tmp579-{os.getpid()}-{time.time_ns()}')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(p)


def reported_claw(folders, roster):
    root = R/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
    result = {}
    for folder in folders:
        for row in read(folder/'report.json').get('scenarios', []):
            task = row['scenario_id']
            if task in roster and row['rounds_total'] == len(read(root/task/'questions.json')):
                result.setdefault(task, row)
    return result


def prepare():
    if (D/'registration.json').exists():
        return read(D/'registration.json')
    D.mkdir(parents=True, exist_ok=True)
    snapshot = read(P/'data/results_snapshot.json')
    rosters = snapshot['protocol']['task_rosters']
    skills_template = read(MAIN/'skills_mild/remaining/job.json')
    gateway_source = MAIN/'sources/skills_mild'
    terminal_source = D/'terminal_source'
    shutil.copytree(A/'paper_skills_round458_20261101/baseline/terminal_source', terminal_source,
                    ignore=shutil.ignore_patterns('__pycache__', '*.log'), dirs_exist_ok=True)
    for name in ['progress_sampling_round355.py','main_experiment_components_round404.py',
                 'tb21_progress_sampling_round355.py','tb21_routing_ablation_round579.py',
                 'tb21_paper_baselines_round401.py','sentinel_author_round401.py','paper_history_round455.py']:
        shutil.copyfile(R/'power_agent'/name, terminal_source/'power_agent'/name)
    entry = terminal_source/'scripts/terminal_trial_entry_round335.py'
    text = entry.read_text().replace("from power_agent.publication_trace_round186 import", 
        "from power_agent import progress_sampling_round355 as _sampling579\nfrom power_agent.main_experiment_components_round404 import install as _install579\n_install579(_sampling579)\nfrom power_agent.publication_trace_round186 import")
    entry.write_text(text)
    tb_template = read(A/'paper_skills_round458_20261101/baseline/jobs/terminalbench_gwa_author/job.json')
    keys = skills_template['key_ids']
    jobs = []
    port = 47900
    def add(name, lane, benchmark, method, template, tasks, prior=(), priority=0, **extra):
        nonlocal port
        port += 1
        folder = D/'jobs'/name
        endpoint = 'http://127.0.0.1:18618' if lane=='remote' else 'http://109.22.117.207:18610'
        job = copy.deepcopy(template)
        for key in ['backend_migration573','skills_workers_by_phase562','skills_ablation552',
                    'deadline_epoch','superseded_round407','task_endpoints']:
            job.pop(key, None)
        job.update(id=name, benchmark=benchmark, folder=str(folder), tag='qwen35',
                   model='Qwen/Qwen3.5-35B-A3B', served_model='Qwen/Qwen3.5-35B-A3B',
                   endpoint=endpoint, endpoints=[endpoint], tasks=list(tasks), seed=111,
                   seed_tasks=list(rosters['ClawArena-Team' if benchmark=='clawarena_audio' else 'TB2.1' if benchmark=='terminalbench' else 'SkillsBench']),
                   port=port, concurrency=4, environment_preparation_limit=3,
                   source=str(gateway_source), slot_directory=str(D/'remote_slots' if lane=='remote' else MAIN/'request_slots'),
                   endpoint_caps538={endpoint:12}, key_ids=keys,
                   shared_assets=skills_template['shared_assets'], skills_template_path=skills_template['skills_template_path'],
                   skills_network_proxy_path=skills_template['skills_network_proxy_path'],
                   source_snapshot=str(terminal_source), shared_physical_slots=False,
                   environment_image='imgc-0ab5tdsjesr71dh6e',
                   gateway_script=str(R/'scripts/experiment_gateway_round579.py'),
                   wait_for_skills_round480=False, reused={}, prior_sources=[],
                   backend_read_timeout=7200., embedding_url='http://127.0.0.1:19851/v1',
                   omni_api_base552='http://109.22.117.207:18912/v1',
                   live_trial_limit=4, per_backend_live_trial_limit=4,
                   native_request_slot_admission=True, attempt_limit=2,
                   cache_transport_round448=True)
        job.update(extra)
        if benchmark == 'clawarena_audio':
            job['all_audio_tasks'] = list(rosters['ClawArena-Team'])
        write(folder/'job.json', job)
        jobs.append(dict(id=name, lane=lane, benchmark=benchmark, method=method, spec=str(folder/'job.json'),
                         folder=str(folder), priority=priority, planned=len(tasks), slots=4,
                         prior_sources=list(map(str,prior))))
    static_audio = A/'experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_fixed_explore_s111'
    static_non = A/'research_supplement_round326_20261021/jobs/11_clawarena_fixed_explore_s111'
    gwa_audio = A/'experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_gwa_author_s111'
    gwa_non = A/'paper_skills_round458_20261101/baseline/jobs/clawarena_gwa_author'
    for name, method, paths, template in [('static_claw_missing','Static anchor',[static_non,static_audio],read(static_audio/'job.json')),
                                           ('gwa_claw_missing','GWA',[gwa_non,gwa_audio],read(gwa_audio/'job.json'))]:
        done = reported_claw(paths, rosters['ClawArena-Team'])
        missing = [t for t in rosters['ClawArena-Team'] if t not in done]
        add(name,'remote','clawarena_audio',method,template,missing,paths,priority=0)
    sentinel = copy.deepcopy(tb_template)
    sentinel.update(policy='sentinel_author', agent_import_path='power_agent.tb21_paper_baselines_round401:SentinelTerminalAgent',
                    calibration_path=str(A/'paper_baselines_round402_20261027/calibration/terminalbench/monitor.pkl'))
    add('sentinel_tb_full','remote','terminalbench','Sentinel',sentinel,rosters['TB2.1'],priority=0)
    for mode,lane in [('shared_phase_parameters','remote'),('untyped_error_recovery','local')]:
        template=copy.deepcopy(tb_template)
        template.update(policy='main_tb404',agent_import_path='power_agent.tb21_routing_ablation_round579:RoutingAblationAgent',
                        routing_ablation579=mode)
        add(mode+'_tb_full',lane,'terminalbench',mode.replace('_',' '),template,rosters['TB2.1'],priority=1)
    reference = read(P/'data/ablation_reference.json')['qwen35|SkillsBench|FCD']
    skill_ref = read(Path(reference['sources'][0])/'job.json')
    template=copy.deepcopy(skills_template)
    template.pop('skills509',None)
    template.update(policy='ablate_error_types',progress_profile=skill_ref['progress_profile'])
    add('shared_phase_parameters_skills_full','local','skillsbench','shared phase parameters',template,
        rosters['SkillsBench'],priority=0,routing_ablation579='shared_phase_parameters')
    claw = read(A/'experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_main_claw404_s111/job.json')
    assert claw['progress_profile']['feedback_mode']=='expanded'
    assert skill_ref['progress_profile']['feedback_mode']=='expanded' and not skill_ref.get('skills509')
    add('shared_phase_parameters_claw_full','remote','clawarena_audio','shared phase parameters',claw,
        rosters['ClawArena-Team'],priority=1,routing_ablation579='shared_phase_parameters')
    reuse = dict(skills_untyped_sources=reference['sources'],claw_untyped_from='qwen35 FCD',
                 automation_static_from='qwen35 Base',
                 reason='Published Skills ablation reference and Claw reference already use expanded feedback, with no precision-specific branch; removing typed error routing leaves the same controller. Static Automation anchor is the existing Base decoder.')
    registration=dict(at=time.time(),hours_per_lane=15,remote_endpoint='http://109.22.128.162:18600',
        local_gate=dict(all_primary_jobs_complete=True,registration=str(MAIN/'registration.json')),
        jobs=jobs,reuse=reuse,total_new_units=sum(j['planned'] for j in jobs),
        protocol='Remote queue starts immediately; local supplement queue waits for both current main evaluations. Each lane admits for15 hours from its own start, then drains in-flight batches. Twelve physical requests per endpoint, first valid including zero, fixed111, unchanged tools/prompts/budgets. No primary run is stopped.')
    write(D/'registration.json',registration)
    return registration


if __name__ == '__main__':
    reg=prepare()
    print(json.dumps(dict(jobs=[dict(id=j['id'],lane=j['lane'],planned=j['planned']) for j in reg['jobs']],total_new_units=reg['total_new_units'])))
