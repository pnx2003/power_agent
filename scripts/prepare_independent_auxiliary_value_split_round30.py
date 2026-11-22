"""R30 label-blind task split helpers; no data download, model, or fitting.

Input inventory contains canonical_task_id and public_instruction only. Canonical
IDs must already be resolved across fragments against the original public source.
This module deliberately does not accept rollout outcomes as split arguments.
"""
import math
import random

MASTER_SEED = 2026103001


def normalize_instruction(text):
    # Preserve content/formula/case; normalize only line endings and edge space.
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def whole_task_split(inventory, excluded_ids, excluded_instructions):
    """Merge exact instruction aliases, quarantine exclusions, then shuffle once.

    All complete metadata tasks, including tasks with no eventual valid labels,
    enter this inventory. No reward-dependent stratification or redraw occurs.
    """
    by_id = {}
    for row in inventory:
        task = row["canonical_task_id"]
        instruction = normalize_instruction(row["public_instruction"])
        if task in by_id and by_id[task] != instruction:
            raise ValueError("Resolve canonical task/instruction conflict before split")
        by_id[task] = instruction
    aliases = {}
    for task, instruction in sorted(by_id.items()):
        aliases.setdefault(instruction, []).append(task)
    banned_text = {normalize_instruction(x) for x in excluded_instructions}
    banned_ids = set(excluded_ids)
    groups = []
    for instruction, tasks in aliases.items():
        groups.append(dict(group=min(tasks), task_ids=tasks,
                           quarantined=bool(banned_ids.intersection(tasks)
                                            or instruction in banned_text)))
    eligible = sorted(x["group"] for x in groups if not x["quarantined"])
    random.Random(MASTER_SEED).shuffle(eligible)
    n_val = math.ceil(len(eligible) / 5)
    validation = set(eligible[:n_val])
    result = {}
    for group in sorted(groups, key=lambda x: x["group"]):
        split = ("quarantine" if group["quarantined"] else
                 "validation" if group["group"] in validation else "training")
        for task in group["task_ids"]:
            result[task] = dict(split=split, group=group["group"])
    return dict(master_seed=MASTER_SEED, assignments=result,
                eligible_task_groups=len(eligible), validation_task_groups=n_val,
                training_task_groups=len(eligible)-n_val,
                shuffled_eligible_groups=eligible,
                exact_instruction_alias_groups=[g["task_ids"] for g in groups
                                                if len(g["task_ids"]) > 1])
