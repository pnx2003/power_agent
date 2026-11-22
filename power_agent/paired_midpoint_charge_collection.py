"""Collection-only native RPC charge evidence; no sampling-law changes."""
import copy,json,time
from paired_midpoint_barrier_collection import MidpointBarrier,PairedMidpointBarrierCollector
from paired_head_barrier_collection import PairedHeadBarrierCollector
from paired_guide_collection import response_record,controller_resources

class ChargeAuditedMidpointBarrier(MidpointBarrier):
    async def arrive(self,role,state,chat,prompt,response,pending):
        if role not in self.arrivals:
            actor=self.actors[role]
            current=actor._collection_current
            responses=current[4]
            charges=[dict(completion_tokens=getattr(r.usage,'completion_tokens',None),
                prompt_tokens=getattr(r.usage,'prompt_tokens',None),
                cache_tokens=getattr(r.usage,'cache_tokens',None),
                cost_usd=getattr(r.usage,'cost_usd',None),
                completion_token_ids_count=len(r.completion_token_ids or []),
                continuation_prefix_tokens=(r.extra or {}).get('context_budget',{}).get('continuation_prefix_tokens'),
                generation_status=(r.extra or {}).get('generation_status')) for r in responses]
            record=dict(schema='midpoint_native_rpc_charge_snapshot_v1',branch_role=role,
                captured_monotonic=time.monotonic(),used=actor.returned_budget.used,
                limit=actor.returned_budget.limit,absolute_deadline=actor._sampling_deadline,
                rpc_charge_records=charges,current_raw_response=response_record(response),
                controller_resources=controller_resources(actor),
                scope='Client completed RPC usage before requesting native pause; not an external-world freeze certificate')
            path=self.owner.logs_dir.parent/f'midpoint-charges-{role}.json'
            path.write_text(json.dumps(record,ensure_ascii=False)+'\n')
            self.owner.collection.setdefault('midpoint_native_charge_paths',{})[str(role)]=str(path)
            self.owner._collection_save()
        return await super().arrive(role,state,chat,prompt,response,pending)

class ChargeAuditedMidpointCollector(PairedMidpointBarrierCollector):
    def _configure_collection_pair(self,worker):
        PairedHeadBarrierCollector._configure_collection_pair(self,worker)
        if self._midpoint_barrier_enabled:ChargeAuditedMidpointBarrier(self,worker)
