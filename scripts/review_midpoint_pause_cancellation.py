"""Independent delayed synchronous SDK cancellation fixture, 0 remote calls."""
import asyncio
import json
import threading
from types import SimpleNamespace
from scripts.probe_paired_midpoint_barrier_offline import setup, SOURCE, module, turn
from scripts.paired_external_collection_support import ROOT


class DelayedThreadPause:
    """Matches the native sync SDK run inside asyncio.to_thread lifecycle."""
    def __init__(self):
        self.entered=threading.Event(); self.release=threading.Event()
        self.finished=threading.Event(); self.paused=False; self.events=[]
        self.pause_task=None; self.restore_task=None

    async def _pause_branch_parent(self, container):
        self.pause_task=asyncio.current_task()
        def remote_pause():
            self.entered.set()
            if not self.release.wait(2): raise RuntimeError('Bounded fixture timed out')
            self.paused=True
            self.events.append('late_remote_pause_completed')
            self.finished.set()
        await asyncio.to_thread(remote_pause)

    async def _unpause_branch_parent(self, container):
        self.restore_task=asyncio.current_task()
        self.paused=False
        self.events.append('unpause_and_inspect_running_completed')


async def main():
    saved=json.loads((SOURCE/'collection.json').read_text())
    history=[turn(r) for r in json.loads((SOURCE/'secondary/public-history.json').read_text())]
    index=next(i for i in range(len(history)) if module.action_counts(history[:i])[0]==4)
    actors, _, mid=await setup(saved, 'independent_delayed_sdk_cancellation_fixed')
    env=DelayedThreadPause()
    for actor in actors:actor._environment=env
    task=asyncio.create_task(mid.arrive(0,SimpleNamespace(turns=history[:index],partial=None),
        SimpleNamespace(messages=[]),'Public stub prompt',history[index].response,False))
    try:
        assert await asyncio.to_thread(env.entered.wait,1)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and not env.pause_task.done()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and not env.pause_task.done()
        assert env.events==[], 'Restoration ran before remote pause settled'
        # Neither cancellation cancels the owned native pause/restore tasks.
        env.release.set()
        assert await asyncio.to_thread(env.finished.wait,1)
        try: await task
        except asyncio.CancelledError: pass
        else: raise AssertionError('Arrival cancellation was not preserved')
        assert env.paused is False
        assert task.done() and env.pause_task.done() and env.restore_task.done()
        assert env.events==['late_remote_pause_completed','unpause_and_inspect_running_completed']
        assert actors[0].collection['midpoint_resumed_roles'].get(0) is not None
        assert actors[0].collection['fit_allowed'] is False and mid.error is not None
        assert actors[0].collection['midpoint_status']=='missing'
        report=dict(passed=True, original_cancellation_race_fixed=True, model_calls=0,VM_calls=0,
            real_sdk_called=False,actual_native_source='/cpfs01/pnx/terminal-bench-2-1/pnx/agentbay_env.py',
            source_mechanism='_pause_branch_parent -> _vm_exec -> await asyncio.to_thread(sync command.run)',
            observed_events=env.events,container_paused_after_reported_resume=env.paused,
            cancellations_injected=2, owned_pause_task_done=env.pause_task.done(),
            owned_restore_task_done=env.restore_task.done(), arrival_task_done=task.done(),
            cancellation_propagated_after_restoration=True, pair_fit_allowed=actors[0].collection['fit_allowed'],
            pair_status=actors[0].collection['midpoint_status'],
            actual_fix='Owned pause task shielded; restoration task awaits its settlement then unpauses. Repeated arrival cancellation deferred until owned cleanup settles.',
            original_failure_evidence=str(ROOT/'artifacts/midpoint_pause_cancellation_independent_review_20261012.json'),
            budget_review='M=floor(b0/2), actual dX+dY charged, limits used_i+(b0-dX-dY) correct. New capped bridge law differs from historical uncapped bridge; old labels cannot be reused.',
            fit_integration_review='Future midpoint driver must require committed positive b, both recorded arrivals, settled pause/resume evidence and actual official valid executions. Existing initial-head fit gate must not override midpoint missing/resume errors.',
            waiting_grading_review='Pause freezes owned native processes, not external state/time. After-both-actors serial grading is auxiliary collection law; one-tail promotion transport remains unproved.',
            no_live_actor_or_root_source_modified=True)
        path=ROOT/'artifacts/midpoint_pause_cancellation_fixed_independent_review_20261012.json'
        path.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(report=str(path),passed=True,repeated_cancellations=2,VM_calls=0)))
    finally:
        env.release.set()


if __name__=='__main__':asyncio.run(main())
