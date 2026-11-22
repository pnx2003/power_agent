"""Read-only feasibility audit for an outcome-supervised continuation value.

This inventory fits at most one explicitly historical, task-crossfit diagnostic
and never exports a critic. Terminal historical labels are attached to whole
trajectories, not treated as independent prefix outcomes.
The entire development task set is excluded before collecting training rows.
"""
import json
import tomllib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from scripts.analyze_v68_results import result_metadata
from scripts.audit_research_selection import verifier_audit

ROOT = Path('/cpfs01/pnx/power_agent')
OUTPUT = ROOT / 'artifacts/onpolicy_value_training_audit_20261011.json'
TASK_ROOT = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
MODEL = 'openai/Qwen/Qwen3.6-35B-A3B'
PRACTICAL = 'power_agent.practical_experience_mh:PracticalExperienceMH'


def read(path):
    return json.loads(Path(path).read_text())


def policy_family(actor):
    kw = actor.get('kwargs', {})
    if actor.get('name') == 'terminus-2' and not actor.get('import_path'):
        return 'plain_base'
    if actor.get('import_path') == PRACTICAL and kw.get('sampling_mode') == 'guide':
        # PracticalExperienceMH overrides the raw diagnostic_arm to guide.
        return 'practical_guide'
    if kw.get('diagnostic_arm') == 'base':
        return 'diagnostic_base'
    return None


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['task']].append(row)
    return dict(trajectories=len(rows), tasks=len(grouped),
        successful_trajectories=sum(r['historical_reward'] == 1 for r in rows),
        unsuccessful_trajectories=sum(r['historical_reward'] == 0 for r in rows),
        tasks_with_replicates=sum(len(v) > 1 for v in grouped.values()),
        tasks_with_both_outcomes=sum(len({r['historical_reward'] for r in v}) > 1 for v in grouped.values()),
        public_predecision_prefixes=sum(r['predecision_prefix_count'] for r in rows),
        prefixes_with_native_prompt_ids=sum(r['native_prompt_prefix_count'] for r in rows),
        trajectory_source_bytes=sum(r['trajectory_bytes'] for r in rows))


def historical_crossfit(rows):
    """Fixed, cheap outcome-prediction diagnostic on one historical prior."""
    import numpy as np
    from scipy.sparse import hstack, csr_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
    from sklearn.preprocessing import StandardScaler

    texts = []
    features = []
    preambles = Counter()
    for row in rows:
        doc = read(row['trajectory'])
        initial = next(s for s in doc['steps'] if s.get('source') == 'user')['message']
        preambles[initial.split('Task Description:', 1)[0]] += 1
        first = next(s for s in doc['steps'] if s.get('source') == 'agent')
        calls = first.get('tool_calls') or []
        commands = '\n'.join(c.get('arguments', {}).get('keystrokes', '') for c in calls)
        observation = '\n'.join(str(r.get('content', '')) for r in (first.get('observation') or {}).get('results', []))
        text = (initial[:12000] + '\nFIRST EXECUTED COMMANDS:\n' + commands[:6000] +
                '\nFIRST PUBLIC TOOL OUTPUT:\n' + observation[:12000])
        texts.append(text)
        lower = observation.lower()
        features.append([len(calls), len(commands), len(observation),
            first.get('metrics', {}).get('completion_tokens') or 0,
            lower.count('error'), lower.count('traceback'), lower.count('not found'),
            lower.count('failed')])
    y = np.array([r['historical_reward'] for r in rows], dtype=int)
    x_numeric = np.log1p(np.array(features, dtype=float))
    folds = np.array([r['task_group_fold'] for r in rows])
    predictions = np.zeros(len(rows)); constant = np.zeros(len(rows))
    fold_results = []
    for fold in sorted(set(folds)):
        train = folds != fold; test = folds == fold
        rate = float(y[train].mean())
        constant[test] = rate
        if len(set(y[train])) < 2:
            predictions[test] = rate
            fold_results.append(dict(fold=int(fold), train=int(train.sum()), test=int(test.sum()), trained=False))
            continue
        vectorizer = TfidfVectorizer(max_features=6000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
        train_text = vectorizer.fit_transform([t for t, keep in zip(texts, train) if keep])
        test_text = vectorizer.transform([t for t, keep in zip(texts, test) if keep])
        scaler = StandardScaler().fit(x_numeric[train])
        train_x = hstack([train_text, csr_matrix(scaler.transform(x_numeric[train]))]).tocsr()
        test_x = hstack([test_text, csr_matrix(scaler.transform(x_numeric[test]))]).tocsr()
        estimator = LogisticRegression(C=1.0, max_iter=500, random_state=1901)
        estimator.fit(train_x, y[train])
        predictions[test] = estimator.predict_proba(test_x)[:, 1]
        fold_results.append(dict(fold=int(fold), train=int(train.sum()), test=int(test.sum()), trained=True,
            train_success_rate=rate, vocabulary_size=len(vectorizer.vocabulary_)))
    def metrics(pred):
        return dict(auc=float(roc_auc_score(y, pred)), brier=float(brier_score_loss(y, pred)),
            logloss=float(log_loss(y, np.clip(pred, 1e-6, 1-1e-6), labels=[0, 1])))
    task_to_indices = defaultdict(list)
    for index, row in enumerate(rows):
        task_to_indices[row['task']].append(index)
    task_delta = np.array([float(np.mean((predictions[idx] - y[idx])**2 - (constant[idx] - y[idx])**2))
        for idx in task_to_indices.values()])
    rng = np.random.default_rng(2026101901)
    boot = [float(np.mean(rng.choice(task_delta, size=len(task_delta), replace=True))) for _ in range(2000)]
    return dict(scope='Historical one-prior early-prefix outcome prediction; not a current-policy value or candidate-action validation.',
        cohort_summary=summarize(rows), feature_time='Immediately after the first recorded tool action and its public observation.',
        distinct_initial_prompt_preambles=len(preambles), initial_prompt_preamble_counts=list(preambles.values()),
        features='Train-fold TF-IDF of initial public task, first commands and first public tool output; eight fixed numeric public-tool features.',
        future_steps_in_features=False, verifier_output_in_features=False,
        model='LogisticRegression C=1.0, fixed before fitting; no hyperparameter search.',
        baseline='Each task-held-out fold uses its training trajectories success fraction as a constant.',
        statistical_unit='One prediction per trajectory; task-grouped folds and task-clustered Brier uncertainty.',
        estimator=metrics(predictions), train_constant=metrics(constant),
        task_mean_brier_delta_model_minus_constant=float(task_delta.mean()),
        task_bootstrap_95pct_brier_delta=np.quantile(boot, [.025, .975]).tolist(),
        fold_results=fold_results,
        predictions=[dict(record_id=r['record_id'], task=r['task'], fold=r['task_group_fold'],
            historical_reward=int(label), probability=float(pred), constant=float(base))
            for r, label, pred, base in zip(rows, y, predictions, constant)],
        parameters_exported=False, deployable_model_saved=False,
        caution='A favorable task-level classifier would not establish within-state candidate ranking, continuation-value calibration, causal reward gains, or unchanged model weights. No actor or online scorer is modified.')


def main():
    manifest = read(ROOT / 'artifacts/research_expanded_boundary_launch_20261011.json')
    v19_tasks = sorted({c['task'] for c in manifest['cells'] if c.get('arm') == 'task_precommit'})
    excluded_tasks = sorted(set(manifest['tasks']) | set(v19_tasks) | {'break-filter-js-from-html'})
    guide = next(c for c in manifest['cells'] if c.get('arm') == 'guide' and
                 c.get('model_name') == MODEL and c.get('config'))
    target_config = read(guide['config'])
    target_actor = target_config['agents'][0]
    target_kw = target_actor['kwargs']
    target_experience = read(target_kw['experience_index_path'])['records']
    roots = [ROOT / 'jobs', Path('/cpfs01/pnx/terminal-bench-2-1/jobs')]
    config_paths = sorted({p.resolve() for root in roots for p in root.glob('*/config.json')})
    configs = []
    for path in config_paths:
        config = read(path)
        actors = config.get('agents') or []
        if not actors:
            continue
        actor = actors[0]
        family = policy_family(actor)
        if family and any(x in (actor.get('model_name') or '') for x in ['Qwen3.5', 'Qwen3.6']):
            configs.append((path, config, actor, family))
    rows = []
    exclusions = Counter()
    excluded_task_trials = Counter()
    seen_results = set()
    experience_equal = {}
    profile_lookup = {}
    profiles = []
    historical_priors = []
    historical_prior_lookup = {}
    for config_path, config, actor, family in configs:
        kw = actor.get('kwargs', {})
        experience_path = kw.get('experience_index_path') if family == 'practical_guide' else None
        if experience_path and experience_path not in experience_equal:
            experience_equal[experience_path] = (read(experience_path).get('records') == target_experience)
        for result_path in sorted(config_path.parent.glob('*/result.json')):
            if str(result_path) in seen_results:
                continue
            seen_results.add(str(result_path))
            # Task membership is fixed before reading any trajectory or reward.
            directory_task = result_path.parent.name.rsplit('__', 1)[0]
            if directory_task in excluded_tasks:
                excluded_task_trials[directory_task] += 1
                continue
            meta = result_metadata(result_path)
            task = meta['task']
            if task in excluded_tasks:
                excluded_task_trials[task] += 1
                continue
            task_config = TASK_ROOT / task / 'task.toml'
            if not task_config.exists():
                exclusions['not_current_tb_task'] += 1
                continue
            if meta['exception'] is not None or meta['reward'] not in [0, 1]:
                exclusions['exception_or_missing_binary_reward'] += 1
                continue
            integrity = verifier_audit(meta)
            if integrity['status'] != 'no_detected_infrastructure_error':
                exclusions[integrity['status']] += 1
                continue
            trajectory_path = result_path.parent / 'agent/trajectory.json'
            if not trajectory_path.exists():
                exclusions['missing_trajectory'] += 1
                continue
            document = read(trajectory_path)
            steps = document.get('steps', [])
            if not any(s.get('source') == 'user' for s in steps):
                exclusions['missing_initial_public_message'] += 1
                continue
            decisions = [s for s in steps if s.get('source') == 'agent']
            if not decisions:
                exclusions['missing_agent_steps'] += 1
                continue
            official = tomllib.loads(task_config.read_text())['agent']['timeout_sec']
            effective = (actor.get('override_timeout_sec') or official) * config.get('timeout_multiplier', 1)
            sampling_budget = kw.get('sampling_budget_sec')
            equivalent_experience = experience_equal.get(experience_path, False)
            initial_message = next(s for s in steps if s.get('source') == 'user')['message']
            condition = None
            if 'ROLLOUT PROPOSAL STRATUM:' in initial_message:
                condition = initial_message.split('ROLLOUT PROPOSAL STRATUM:', 1)[1].split('Current terminal state:', 1)[0].strip()
            observed_agent = document.get('agent', {})
            resource_profile = dict(policy_family=family, actor_import=actor.get('import_path'),
                model=actor['model_name'], temperature=kw.get('temperature', 1),
                reply_cap=kw.get('llm_kwargs', {}).get('max_tokens'),
                whole_output_cap=kw.get('total_token_limit'),
                effective_agent_timeout_sec=effective, official_agent_timeout_sec=official,
                sampling_budget_sec=sampling_budget,
                action_limit=kw.get('meaningful_action_limit'), max_turns=kw.get('max_turns'),
                summarization_threshold=kw.get('proactive_summarization_threshold'),
                repeated_action_limit=kw.get('repeated_action_limit'),
                sampling_boundary_reserve_sec=kw.get('sampling_boundary_reserve_sec'),
                public_review_limit=kw.get('public_review_limit'),
                experience_records_equal_current=equivalent_experience,
                experience_index=experience_path,
                trajectory_agent_version=observed_agent.get('version'),
                trajectory_agent_name=observed_agent.get('name'),
                rollout_proposal_stratum=condition)
            actor_contract = json.loads(json.dumps(actor))
            for key in ['name', 'n_concurrent', 'concurrency_group']:
                actor_contract.pop(key, None)
            for key in ['api_base', 'sampling_seed', 'record_terminal_session', 'collect_rollout_details']:
                actor_contract.get('kwargs', {}).pop(key, None)
            prior_contract = dict(actor_contract=actor_contract,
                timeout_multiplier=config.get('timeout_multiplier', 1),
                environment_import=config.get('environment', {}).get('import_path'),
                recorded_actor_name=observed_agent.get('name'), recorded_actor_version=observed_agent.get('version'),
                rollout_proposal_stratum=condition)
            prior_key = json.dumps(prior_contract, sort_keys=True)
            if prior_key not in historical_prior_lookup:
                historical_prior_lookup[prior_key] = len(historical_priors)
                historical_priors.append(dict(historical_prior_id=len(historical_priors), **prior_contract))
            # Literal serialized profiles, no digest identifiers. Paths and
            # declared versions remain separate provenance, not weight proofs.
            profile_key = json.dumps(resource_profile, sort_keys=True)
            if profile_key not in profile_lookup:
                profile_lookup[profile_key] = len(profiles)
                profiles.append(dict(profile_id=len(profiles), **resource_profile))
            drift = []
            if actor['model_name'] != MODEL:
                drift.append('actor_model')
            if family != 'practical_guide':
                drift.append('actor_policy_and_prompt')
            if kw.get('temperature', 1) != target_kw['temperature']:
                drift.append('temperature')
            if kw.get('llm_kwargs', {}).get('max_tokens') != 80000:
                drift.append('reply_cap')
            if kw.get('total_token_limit') != 131072:
                drift.append('whole_output_cap')
            if effective != official:
                drift.append('agent_deadline')
            if sampling_budget != official:
                drift.append('sampling_deadline')
            if kw.get('meaningful_action_limit') != 128:
                drift.append('meaningful_action_limit')
            if not equivalent_experience:
                drift.append('experience_policy')
            if kw.get('sampling_boundary_reserve_sec') != target_kw['sampling_boundary_reserve_sec']:
                drift.append('finishing_time_reserve')
            # Matching the exposed contract remains weaker than verified
            # current weights, exact continuation prefix, and environment state.
            execution = meta.get('agent_execution') or {}
            elapsed = None
            if execution.get('started_at') and execution.get('finished_at'):
                elapsed = (datetime.fromisoformat(execution['finished_at'].replace('Z', '+00:00')) -
                           datetime.fromisoformat(execution['started_at'].replace('Z', '+00:00'))).total_seconds()
            prefix_refs = []
            decoded_before = 0
            for index, step in enumerate(steps):
                if step.get('source') != 'agent':
                    continue
                metrics = step.get('metrics') or {}
                native = metrics.get('prompt_token_ids')
                output = metrics.get('completion_tokens')
                if output is None:
                    output = len(metrics.get('completion_token_ids') or [])
                prefix_refs.append(dict(step_index=index, step_id=step.get('step_id'),
                    decoded_tokens_before=decoded_before,
                    native_prompt_ids_retained=isinstance(native, list) and bool(native)))
                decoded_before += output or 0
            rows.append(dict(record_id=len(rows), task=task, model=actor['model_name'],
                policy_family=family, profile_id=profile_lookup[profile_key],
                historical_prior_id=historical_prior_lookup[prior_key],
                config=str(config_path), result=str(result_path), trajectory=str(trajectory_path),
                historical_reward=meta['reward'], actor_elapsed_sec=elapsed,
                result_output_tokens=meta['n_output_tokens'],
                nominal_current_contract_match=not drift,
                current_contract_drift=drift,
                predecision_prefix_count=len(decisions),
                native_prompt_prefix_count=sum(p['native_prompt_ids_retained'] for p in prefix_refs),
                prefix_refs=prefix_refs, trajectory_bytes=trajectory_path.stat().st_size,
                clean_verifier_log=str(integrity['path']),
                continuation_semantics='Observed return under the historical continuation policy and original budget; not current Q0 ground truth.'))
    tasks = sorted({r['task'] for r in rows})
    folds = {task: index % 5 for index, task in enumerate(tasks)}
    for row in rows:
        row['task_group_fold'] = folds[row['task']]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['profile_id']].append(row)
    profile_counts = [dict(profile_id=pid, **summarize(group)) for pid, group in sorted(grouped.items())]
    prior_groups = defaultdict(list)
    for row in rows:
        prior_groups[row['historical_prior_id']].append(row)
    prior_counts = sorted([dict(historical_prior_id=pid, **summarize(group)) for pid, group in prior_groups.items()],
        key=lambda r: (-r['trajectories'], -r['tasks'], r['historical_prior_id']))
    candidates = [p for p in prior_counts if p['tasks'] >= 40 and p['trajectories'] >= 60]
    diagnostic = historical_crossfit(prior_groups[candidates[0]['historical_prior_id']]) if candidates else dict(fitted=False, reason='No homogeneous historical prior has at least 40 tasks and 60 trajectories.')
    if candidates:
        diagnostic['historical_prior_id'] = candidates[0]['historical_prior_id']
    current = [r for r in rows if r['nominal_current_contract_match']]
    guide_rows = [r for r in rows if r['policy_family'] == 'practical_guide']
    tmax = read(ROOT / 'artifacts/tmax_training_value_label_audit_20261011.json')
    out = dict(at=datetime.now(timezone.utc).isoformat(), offline_only=True,
        actor_trained=False, critic_fit=bool(candidates), labels_exported_online=False,
        scan_scope='Only two explicit job roots, immediate config.json and one trial level; no frozen-source recursion.',
        target=dict(model=MODEL, policy_family='practical_guide', reply_cap=80000,
            whole_output_cap=131072, official_agent_deadline=True,
            sampling_budget_equals_official=True, action_limit=128,
            exemplar_config=guide['config'],
            weights_identical_verified=False),
        evaluation_tasks_preexcluded=excluded_tasks, v19_evaluation_tasks=v19_tasks,
        scanned_configs=len(config_paths), eligible_policy_configs=len(configs),
        excluded_task_trial_counts=dict(excluded_task_trials), exclusions=dict(exclusions),
        summary=summarize(rows),
        current_contract_matched=summarize(current),
        same_model_historical=summarize([r for r in rows if r['model'] == MODEL]),
        historical_practical_guide=summarize(guide_rows),
        current_drift_counts=dict(Counter(d for r in rows for d in r['current_contract_drift'])),
        model_policy_counts=[dict(model=model, policy_family=family,
            **summarize([r for r in rows if r['model'] == model and r['policy_family'] == family]))
            for model, family in sorted({(r['model'], r['policy_family']) for r in rows})],
        task_group_split=dict(rule='Five folds assigned by lexicographic task order modulo five, before label-based model choices.',
            assignment=folds, no_task_crosses_folds=True,
            fold_counts=[dict(fold=i, **summarize([r for r in rows if r['task_group_fold'] == i])) for i in range(5)]),
        profiles=profiles, profile_counts=profile_counts, rows=rows,
        historical_priors=historical_priors, historical_prior_counts=prior_counts,
        historical_prior_cohort_rule='Literal actual recorded actor name/version and proposal-stratum text plus raw actor config excluding endpoint, random seed and recording-only metadata. Never pool a declared base config whose recorded agent or stratum differs. Matching declarations cannot certify fixed historical serving weights.',
        historical_crossfit=diagnostic,
        binary_soft_value=dict(convention='beta is temperature / KL coefficient; root lambda=1/beta.',
            exact='V_beta(h)=beta*log(1+(exp(1/beta)-1)*q(h)); q(h)=P_prior(R=1|h, remaining_budget).',
            likelihood='z_lambda(h)=E_prior[exp(lambda R)|h]=1+(exp(lambda)-1)*q(h).',
            requirement='Binary terminal reward, matching continuation prior and resource state; useful q calibration is not implied by process-score AUC.'),
        existing_prefix_audit=dict(records=1012, initial_repeated_prefix_cohorts=0,
            role='Earlier action-boundary-domain inventory; not an exhaustive continuation-value dataset. This audit retains long first replies and poll-first trajectories.'),
        tmax=dict(source=tmax['source'], author_success_membership=tmax['success_trial_names_also_in_all'],
            all_not_in_success_unknown=tmax['all_trial_names_not_in_success'],
            model='Qwen/Qwen3.6-27B', explicit_binary_verifier_labels=False,
            logged_behavior_logprobs=False, reason='Unknown membership cannot be relabeled as failure; teacher policy does not identify current prior continuation value.'),
        limitations=[
            'A clean verifier log only screens detected infrastructure failures; it is not proof of full evaluator validity.',
            'Terminal rewards repeated over all prefixes yield correlated observations. Statistical units are task and trajectory, not prefix count.',
            'The manifest retains public trajectory references. Hidden container state, prompt summarization, remaining wall time and historical weights are not fully reconstructed.',
            'Native prompt-token presence certifies a recorded model input, not environment snapshot equivalence or repeated iid continuation rollouts.',
            'Folds prevent same-task prefix leakage inside this historical diagnostic dataset. All historical TB labels remain in-domain development evidence, not untouched held-out benchmark evidence.',
            'Behavior logprobs are not needed to regress returns on truly current-prior rollouts. Without them or known overlap, historical policy drift cannot be corrected by asserting importance weights.',
            'One historical return is a noisy target for its historical policy; it is not a counterfactual label for a newly proposed candidate action.'],
        decision='Do not deploy a current-Q0 value head from pooled historical prefixes. A homogeneous historical cohort supports the explicitly historical task-grouped diagnostic recorded here. Interpret its Brier/logloss against the training-fold constant before deciding whether more semantic representation work is justified. Recover or collect matching-prior and resource-budget verified rollouts disjoint from the development/evaluation tasks before making current-Q claims.',
        primary_sources=['https://arxiv.org/html/2606.05296v1',
            'https://github.com/layer6ai-labs/Agentic-Monte-Carlo'])
    OUTPUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(report=str(OUTPUT), summary=out['summary'],
        current_contract_matched=out['current_contract_matched'],
        historical_practical_guide=out['historical_practical_guide'],
        model_policy_counts=out['model_policy_counts'], exclusions=out['exclusions'])))


if __name__ == '__main__':
    main()
