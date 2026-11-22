"""Fixed matched-pair loss and diagnostics; CPU only, no fitted defaults."""
from collections import defaultdict
import random
import numpy as np
from scipy.special import expit


def row_key(row):
    return (row['fragment'], row['member'], row['record_index'])


def public_instruction(prompt):
    import re
    messages = re.findall(r'<\|im_start\|>user\n(.*?)<\|im_end\|>', prompt, re.S)
    if not messages:
        return None, 'no_first_original_user_message'
    value = messages[0]
    prefix = 'Please solve this task:\n\n'
    suffix = '\n\nYou can execute bash commands and edit files'
    if value.startswith(prefix) and suffix in value:
        return value[len(prefix):value.index(suffix)].strip(), 'exact_teacher_wrapper_removed'
    return value.strip(), 'first_user_message_wrapper_uncertain'


def teacher_sections(public):
    """Canonical public schema, preserving the original teacher bash semantics."""
    import json
    import re
    instruction, extraction = public_instruction(public['public_prompt'])
    if instruction is None:
        raise ValueError('No first original user instruction')
    raw = public['first_assistant_raw']
    if '</think>' in raw:
        reasoning, content = raw.split('</think>', 1)
        if reasoning.startswith('<think>'):
            reasoning = reasoning[len('<think>'):]
    else:
        reasoning, content = '', raw
    blocks = re.findall(r'<tool_call>(.*?)</tool_call>', content, re.S)
    if content.count('<tool_call>') != len(blocks) or content.count('</tool_call>') != len(blocks):
        raise ValueError('Incomplete original tool_call; no format repair')
    calls = []
    for block in blocks:
        function = re.fullmatch(r'\s*<function=([^>]+)>(.*?)</function>\s*', block, re.S)
        if function is None:
            raise ValueError('Original tool_call function cannot be parsed without repair')
        arguments = {}
        body = function[2]
        parameters = list(re.finditer(r'<parameter=([^>]+)>(.*?)</parameter>', body, re.S))
        residual = re.sub(r'<parameter=[^>]+>.*?</parameter>', '', body, flags=re.S)
        if residual.strip():
            raise ValueError('Original function arguments cannot be parsed without repair')
        for parameter in parameters:
            if parameter[1] in arguments:
                raise ValueError('Duplicate original parameter; no fabricated argument overwrite')
            arguments[parameter[1]] = parameter[2].strip()
        calls.append(dict(name=function[1], arguments=arguments))
    feedback = public['first_tool_feedback_raw']
    wrapped = re.fullmatch(r'<\|im_start\|>user\n<tool_response>(.*?)</tool_response>\n<\|im_end\|>', feedback, re.S)
    if wrapped is None:
        raise ValueError('Missing exact adjacent public tool_response wrappers')
    head = dict(reasoning_content=reasoning, content=content, tool_calls=calls)
    observed = dict(content=wrapped[1], feedback_role='teacher_persistent_bash_output')
    return dict(instruction=instruction, initial_head=json.dumps(head, ensure_ascii=False, sort_keys=True),
        first_action_feedback=json.dumps([observed], ensure_ascii=False, sort_keys=True)), extraction


def group_key(row):
    return (row['task'], row['fragment'], row['step'])


def contrast_groups(rows, labels, split):
    """Original task/fragment/step, never merge instruction aliases for pairing."""
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        if row['split'] == split:
            grouped[group_key(row)].append(i)
    groups = []
    for key, indices in grouped.items():
        positive = np.array([i for i in indices if labels[i] == 1], dtype=np.int64)
        negative = np.array([i for i in indices if labels[i] == 0], dtype=np.int64)
        groups.append(dict(key=key, canonical_group=rows[indices[0]]['canonical_group'],
            positive=positive, negative=negative, rows=indices,
            contrast=bool(len(positive) and len(negative))))
    return groups


def objective(theta, vectors, groups, l2=.01, positive_chunk=128):
    """Equal contrast-group means of all positive×negative logistic pairs."""
    active = [g for g in groups if g['contrast']]
    if not active:
        raise ValueError('No real verified training contrast groups; no fit is identifiable')
    loss = l2/2*float(theta@theta)
    gradient = l2*theta.copy()
    for group in active:
        xp, xn = vectors[group['positive']], vectors[group['negative']]
        negative_scores = xn@theta
        weight = 1/(len(active)*len(xp)*len(xn))
        for offset in range(0, len(xp), positive_chunk):
            block = xp[offset:offset+positive_chunk]
            margin = (block@theta)[:, None]-negative_scores[None, :]
            loss += weight*float(np.logaddexp(0., -margin).sum())
            residual = -expit(-margin)*weight
            gradient += block.T@residual.sum(axis=1)-xn.T@residual.sum(axis=0)
    return float(loss), gradient


def pair_auc(scores, positive, negative):
    if not len(positive) or not len(negative):
        return None
    negatives = np.sort(scores[negative])
    values = scores[positive]
    left = np.searchsorted(negatives, values, side='left')
    right = np.searchsorted(negatives, values, side='right')
    return float(np.mean((left+.5*(right-left))/len(negatives)))


def group_metrics(scores, groups):
    return [dict(task=g['key'][0], fragment=g['key'][1], step=g['key'][2],
        canonical_group=g['canonical_group'], positive_rows=len(g['positive']),
        negative_rows=len(g['negative']), unverified_rows=len(g['rows'])-len(g['positive'])-len(g['negative']),
        positive_negative_pairs=len(g['positive'])*len(g['negative']),
        pair_AUC=pair_auc(scores, g['positive'], g['negative']),
        instruction_only_AUC=.5 if g['contrast'] else None,
        effective_loss_group_weight='equal contrast-group total; single-label/NULL group weight0')
        for g in groups]


def whole_task_bootstrap(metrics, validation_clusters, seed=2026103002, draws=2000):
    """Draw all metadata-eligible validation alias clusters, keeping all phases."""
    bycluster = defaultdict(list)
    for row in metrics:
        if row['pair_AUC'] is not None:
            bycluster[row['canonical_group']].append(row['pair_AUC'])
    clusters = sorted(validation_clusters)
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        sampled = rng.choices(clusters, k=len(clusters)) if clusters else []
        scores = [score for task in sampled for score in bycluster[task]]
        if scores:
            values.append(float(np.mean(scores)))
    return dict(seed=seed, requested_draws=draws, defined_draws=len(values),
        undefined_no_contrast_draws=draws-len(values),
        metadata_validation_alias_clusters=len(clusters),
        interval95_percentile=np.quantile(values, [.025, .975]).tolist() if values else None,
        resampling_unit='Whole metadata-eligible alias task cluster; all original task/phase pair endpoints retained together',
        zero_contrast_cluster_law='Sampled and reported; contributes no defined AUC, no fake .5 or zero',
        scope='Finite source validation bootstrap; no current-model value or agent gain guarantee')
