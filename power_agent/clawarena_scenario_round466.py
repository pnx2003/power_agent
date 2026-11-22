"""Identify current Claw scenarios from the public run specification."""
import json


def scenario_ids(inventory, job=None):
    if job and job.get('benchmark')=='clawarena':
        return list(job['tasks'])
    return [row['scenario_id'] for row in inventory if row['status']=='queued']


def identify_scenario(messages, allowed):
    public=json.dumps(messages,ensure_ascii=False)
    return next((name for name in allowed if name in public),None)
