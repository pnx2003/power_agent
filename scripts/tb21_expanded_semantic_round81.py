"""Fixed original task pairs testing native semantic MH prefix width 2048."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import tb21_grounded_repair_round73 as controller

TAG = 'round81_20261013'
SOURCE = ROOT/'artifacts'/('tb21_expanded_semantic_source_'+TAG)
MANIFEST = ROOT/'artifacts'/('tb21_expanded_semantic_manifest_'+TAG+'.json')
STATE = ROOT/'artifacts'/('tb21_expanded_semantic_queue_'+TAG+'.json')
REPORT = ROOT/'artifacts'/('tb21_expanded_semantic_analysis_'+TAG+'.json')
REFERENCE = ROOT/'artifacts/tb21_semantic_repair_manifest_round78_20261013.json'
ARM = 'semantic_repair_q0mh2048'


def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    previous = json.loads(REFERENCE.read_text())
    shutil.copytree(previous['source_snapshot'], SOURCE, ignore=shutil.ignore_patterns('__pycache__'))
    for file in ('bounded_repair_sampling_round72.py', 'semantic_repair_sampling_round81.py'):
        shutil.copyfile(ROOT/'power_agent'/file, SOURCE/'power_agent'/file)
    for file in ('tb21_expanded_semantic_round81.py', 'tb21_grounded_repair_round73.py'):
        shutil.copyfile(ROOT/'scripts'/file, SOURCE/'scripts'/file)
    driver = SOURCE/'scripts/tb21_two_machine_round68.py'
    driver.write_text(driver.read_text().replace(
        'from power_agent.semantic_repair_sampling_round77 import SemanticRepairTB21Agent as TB21LocalSamplingAgent',
        'from power_agent.semantic_repair_sampling_round81 import ExpandedSemanticRepairTB21Agent as TB21LocalSamplingAgent'))
    configs = ROOT/'artifacts'/('tb21_expanded_semantic_configs_'+TAG)
    configs.mkdir()
    trials = ROOT/'artifacts'/('tb21_expanded_semantic_trials_'+TAG)
    rows = []
    for control in previous['rows']:
        if control['arm'] != 'semantic_repair_q0mh':
            continue
        name = control['name'].replace('semantic_repair_q0mh', ARM).replace('round78', 'round81').replace('_endpoint_refill1', '')
        config = json.loads(Path(control['configuration']).read_text())
        config.update(trial_name=name, trials_dir=str(trials))
        config['agent'].update(name='tb21-expanded-semantic-round81',
            import_path='power_agent.semantic_repair_sampling_round81:ExpandedSemanticRepairTB21Agent', concurrency_group=name)
        config['agent']['kwargs'].update(experiment_arm=ARM, repair_index_path=str(SOURCE/'repair_memory.json'),
            experience_index_path=str(SOURCE/'compiled_training_experience.json'))
        path = configs/(name+'.json')
        controller.write(path, config)
        row = dict(control, name=name, arm=ARM, pool='full', configuration=str(path), outcome=str(trials/name/'outcome.json'), phase='registered')
        for key in ('pid', 'log', 'exit_code'):
            row.pop(key, None)
        rows.append(row)
    record = dict(previous, rows=rows, arms=[ARM], source_snapshot=str(SOURCE),
        MH_width=2048, admission_pool='full', target='q0(native stopping-prefix of at most2048tokens)*exp(2B)',
        minimum_output_budget_before_event=6144, same_width_fixed_before_both_draws=True,
        incomplete_fragment_scoring_does_not_assume_unseen_tail=True,
        motivation='Independent executed long-heredoc repairs have identical128-token prefixes but distinct outcomes; full fragments distinguish all three error classes.',
        mechanism_evidence=str(ROOT/'artifacts/repair_prefix_observability_native_round80_20261013.json'),
        control_manifest=str(REFERENCE), changed_factor='Native candidate prefix cap128 ->2048; all other actor parameters and experience unchanged.',
        primary_comparisons=[ARM+' vs semantic_repair_q0mh', ARM+' vs bounded_noguide', ARM+' vs base'])
    controller.write(MANIFEST, record)
    return record


def analyze():
    current = json.loads(MANIFEST.read_text())
    paths = [MANIFEST, REFERENCE, ROOT/'artifacts/tb21_grounded_repair_manifest_round73_20261013.json',
        ROOT/'artifacts/tb21_q0_repair_manifest_round74_20261013.json']
    by = {}
    qualifications = []
    for path in paths:
        for row in json.loads(path.read_text())['rows']:
            file = Path(row['outcome'])
            outcome = json.loads(file.read_text()) if file.exists() else {}
            if row['stage'] != 'screen12':
                if path == MANIFEST and outcome.get('phase') == 'terminal':
                    qualifications.append(outcome)
                continue
            by[row['task'], 'base'] = json.loads(Path(row['base_outcome']).read_text())
            if outcome.get('phase') == 'terminal':
                by[row['task'], row['arm']] = outcome

    def valid(outcome):
        return outcome.get('raw_reward') in (0, 1) and all(outcome.get(k)
            for k in ('actual_resources_verified', 'output_charge_verified', 'cleanup_complete'))

    arms = ('base', 'bounded_noguide', 'bounded_repair_q0mh', 'semantic_repair_q0mh', 'verified_recovery_lesson', ARM)
    report = dict(arms={}, paired={}, qualifications=qualifications, development_screen_not_holdout=True,
        method_exceeds_base_confirmed=False, Fable_calls=0)
    for arm in arms:
        outcomes = [by[t, arm] for t in current['tasks'] if (t, arm) in by]
        good = [d for d in outcomes if valid(d)]
        events = [x for d in good for x in (d.get('actor_metadata') or {}).get('metadata', {}).get('tb21_round61', {}).get('local_prefix_records', [])]
        report['arms'][arm] = dict(completed=len(outcomes), verified=len(good),
            verified_successes=sum(d['raw_reward'] == 1 for d in good), invalid=len(outcomes)-len(good),
            physical_output=sum(d.get('physical_RPC', {}).get('known_output_tokens', 0) for d in good),
            MH_updates=len(events), nonzero_B_differences=sum(x['primary_B'] != x['proposal_B'] for x in events))
    for control in arms[:-1]:
        pairs = [(t, by[t, ARM], by[t, control]) for t in current['tasks'] if (t, ARM) in by and (t, control) in by]
        pairs = [(t, a, b) for t, a, b in pairs if valid(a) and valid(b)]
        report['paired'][ARM+'_vs_'+control] = dict(evaluable_pairs=len(pairs),
            wins=sum(a['raw_reward'] > b['raw_reward'] for _, a, b in pairs),
            losses=sum(a['raw_reward'] < b['raw_reward'] for _, a, b in pairs),
            method_successes=sum(a['raw_reward'] == 1 for _, a, _ in pairs),
            control_successes=sum(b['raw_reward'] == 1 for _, _, b in pairs),
            tasks=[t for t, _, _ in pairs], incomplete=len(pairs) != len(current['tasks']))
    controller.write(REPORT, report)
    return report


def configure():
    controller.TAG = TAG
    controller.SOURCE = SOURCE
    controller.MANIFEST = MANIFEST
    controller.STATE = STATE
    controller.REPORT = REPORT
    controller.ARMS = (ARM,)
    controller.WORKER_FILENAME = Path(__file__).name
    controller.ADDITIONAL_NATIVE_PREFIX = 'semantic_repair_native'
    controller.analyze = analyze


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--schedule', action='store_true')
    parser.add_argument('--trial')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(dict(registered=len(prepare()['rows']), launched=False)))
    else:
        configure()
        if args.schedule:
            controller.schedule()
        elif args.trial:
            asyncio.run(controller.trial(args.trial))
        elif args.analyze:
            print(json.dumps(analyze()))
