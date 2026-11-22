"""Author controllers with explicit public-history restoration and branch scope."""
from power_agent.paper_history_round455 import PublicHistory
from power_agent.sentry_chat_round400 import SentryChat,cycles_from_messages
from power_agent.sentry_paper_round400 import Sentry
from power_agent.sentinel_author_round401 import Sentinel


class SentryChat455(SentryChat):
    def __init__(self,objective,schema,playbook,call,emit):
        super().__init__(objective,schema,playbook,call,emit)
        self.history455=PublicHistory();self.configuration455=(objective,schema,playbook,emit)

    async def prepare(self,messages):
        restored,branch=self.history455.reconcile(messages)
        if branch:
            objective,schema,playbook,emit=self.configuration455
            call=self.engine.call
            await self.engine.finalize()
            self.engine=Sentry(objective,schema,playbook,call,emit)
            self.observed=0;self.interventions=[]
            emit(dict(component='history_branch_new_episode',public_cycles=len(cycles_from_messages(restored))))
        cycles=cycles_from_messages(restored);guidance=None
        for cycle in cycles[self.observed:]:
            proposal=await self.engine.observe(cycle);self.observed+=1
            if proposal:guidance=proposal
        if guidance:self.interventions.append((len(restored),guidance))
        return guidance

    def actor_messages(self,messages):
        return super().actor_messages(self.history455.messages)


class Sentinel455(Sentinel):
    def __init__(self,calibration_path,objective,emit):
        super().__init__(calibration_path,objective,emit)
        self.history455=PublicHistory();self.configuration455=(calibration_path,objective,emit)

    def prepare(self,messages):
        restored,branch=self.history455.reconcile(messages)
        if branch:
            path,objective,emit=self.configuration455
            # Branches get their own monitor/recovery ledger. World effects
            # remain in the supplied public history; no world rollback claimed.
            history=self.history455
            super().__init__(path,objective,emit);self.history455=history
            emit(dict(component='history_branch_new_episode',public_cycles=len(cycles_from_messages(restored))))
        return super().prepare(restored)
