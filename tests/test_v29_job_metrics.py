import asyncio
from types import SimpleNamespace

from harbor.job import Job
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobStats
from harbor.models.trial.config import TaskConfig

from scripts.run_tb21_v29_job import ExplicitSourceJob


def test_first_scored_explicit_task_updates_progress_without_cancelling_siblings():
    task=TaskConfig(path='/task',source='tasks')
    config=JobConfig(tasks=[task])
    metrics=asyncio.run(ExplicitSourceJob._resolve_metrics(config,[task]))
    job=object.__new__(ExplicitSourceJob)
    job._metrics=metrics
    key=JobStats.format_agent_evals_key('v29-single','local-model','tasks')
    job._live_rewards={key:{'first-trial':{'reward':1.0}}}
    updates=[]
    event=SimpleNamespace(config=SimpleNamespace(task=task),
        result=SimpleNamespace(agent_info=SimpleNamespace(name='v29-single',
                                                         model_info=SimpleNamespace(name='local-model'))))
    progress=SimpleNamespace(update=lambda *args,**kwargs:updates.append(kwargs))
    Job._update_metric_display(job,event,progress,1)
    assert len(metrics['tasks'])==1
    assert updates and '1.000' in updates[0]['description']
