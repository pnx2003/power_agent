"""Read-only native hook/budget feasibility review; no actor/VM launch."""
import inspect,json,time
from types import SimpleNamespace
from scripts.paired_external_collection_support import ROOT,head_module
from power_agent.diagnostic_experience_power import ReturnedTokenBudget,TotalDecodeExhausted

def main():
    cases=[]
    for L,P,cX,cY in [(8192,0,289,825),(131072,100,1200,1600),(8192,0,344,451)]:
        B=L-P-cX-cY
        for dX,dY in [(0,0),(1,2),(B//3,B//4),(B,0),(B//2,B-B//2),(B,B)]:
            b=B-dX-dY;used=[P+cX+dX,P+cY+dY]
            if b>=0:
                limits=[u+b for u in used]
                assert limits[0]==P+cX+B-dY and limits[1]==P+cY+B-dX
                assert P+cX+cY+dX+dY+b==L
                assert all(limit-u==b for limit,u in zip(limits,used))
                assert sum(limits)-P==L+b
            cases.append(dict(L=L,P=P,heads=[cX,cY],initial_B=B,progress_costs=[dX,dY],common_b=b,valid_resource_target=b>=0))
    # Call the actual frozen MRO gate without invoking any actor constructor,
    # model or environment: it also gates tool execution after a paid response.
    fixture=object.__new__(head_module.PairedHeadBarrierCollector)
    fixture._mcmc_steps=0;fixture._sampling_deadline=time.monotonic()+100;fixture._loop_stop=False
    fixture._retained=SimpleNamespace(turns=[]);fixture._max_episodes=1000000
    fixture.returned_budget=ReturnedTokenBudget(10);fixture.returned_budget.used=10
    try:fixture._require_sampling_budget('exact_token_action')
    except TotalDecodeExhausted as error:b0_error=str(error)
    else:raise AssertionError('Actual b0 tool gate unexpectedly allowed action')
    assert b0_error=='total_returned_decode_limit'
    f8=json.loads((ROOT/'artifacts/actual_pre_tool_value_telemetry_readback_20261012.json').read_text())
    initial=[r for r in f8['records']if r['boundary']==0];mid=[r for r in f8['records']if r['boundary']==4]
    initial=sorted(initial,key=lambda r:r['role']);mid=sorted(mid,key=lambda r:r['role'])
    d=[m['budget']['used']-a['budget']['used']for m,a in zip(mid,initial)];B=initial[0]['budget']['remaining'];b=B-sum(d)
    example=dict(source=f8['directory'],initial_B=B,initial_heads=[r['budget']['used']for r in initial],midpoint_used=[r['budget']['used']for r in mid],progress_costs=d,
        counterfactual_common_b=b,counterfactual_branch_limits=[r['budget']['used']+b for r in mid],
        actual_old_labels_not_reusable_for_new_budget=True,common_budget_not_applied_to_old_trial=True)
    plan=dict(at=time.time(),review_only=True,actor_calls=0,model_calls=0,VM_calls=0,live_actors_modified=False,new_third_protocol_actors_started=False,
        budget=dict(formula='B=L-P-cX-cY-Oinitial; di=returned_budget.used_i-initial_barrier.branch_resource_states[i].used; bmid=B-dX-dY-Omid',
            scorer_Oinitial=0,scorer_Omid=0,di_includes='All actual returned decode charged since initial head barrier, including failed redraws, partial chunks and the complete current midpoint raw response',
            branch_new_limit='current_used_i + bmid; never reset used or rewrite raw native context',
            deployment_global_identity='P+cX+cY+dX+dY+Oinitial+Omid+bmid=L',
            auxiliary_collection_ceiling='If each paid auxiliary tail consumes <=bmid, aggregate returned cost <=L+bmid (prefix paid once). This is not two-tail deployment cost.',
            deadline='Preserve actual _sampling_deadline. Native source initializes sampling_budget_sec minus sampling_boundary_reserve_sec (600-90 here); do not reset to a fresh600s.',
            fixed_same_controller_limits=True,meaningful_boundary='First complete raw response when action_counts(state.turns)[0]==4, before _turn_from_response/_advance_turn_in_branch. Fixed one shot per branch, terminal/empty-command responses included.'),
        minimal_hooks=[
            dict(function='PairedHeadBarrierCollector._select_action_response',change='Separate future-only subclass/opt-in: retain current initial head arrive; then await distinct midpoint barrier at fixed4; only afterward capture immutable midpoint resources/telemetry and return the identical raw response. Do not call parent telemetry before midpoint clamp.',native_source=str(ROOT/'artifacts/research_action_boundary_v2_source_20261011/power_agent/factorial_artifact_mcmc_power.py'),native_line=673),
            dict(function='PairedGuideCollector._configure_collection_pair',change='Attach one shared midpoint barrier to already-live primary/secondary. No new fork/checkpoint/actor required.'),
            dict(function='PairedGuideCollector._promote',change='Notify primary stopped-before-midpoint BEFORE awaiting secondary task, so normal short terminal cannot leave peer blocked at its midpoint.'),
            dict(function='PairedGuideCollector._continue_secondary',change='Finally notify secondary stop if not arrived/committed; cover normal terminal, token/time/controller exhaustion and cancellation. Preserve native interrupted-turn publication and partial state.'),
            dict(function='PairedHeadBarrierCollector._extend_exact_state',change='An exception may notify missing midpoint; native normal terminal still needs explicit stop notification above. Never redraw or infer zero reward.'),
            dict(function='run_paired_external_guide_collection/head_pair_validity + exporter',change='New target/protocol/directory and midpoint-specific fit gates/resources/prefixes; do not fit final intervention outcomes to unchanged initial-guide Q. Preserve initial head evidence as cost/provenance only.')],
        edge_cases=dict(before4_terminal='Explicit midpoint_not_reached. Wake peer; no redraw, no zero label. A declared fail-open survivor can retain its original initial tail budget and raw response, but midpoint-fit remains false.',
            partial_generation='Keep native partial stage law. Arrive only on complete, so returned-budget deltas include earlier paid partial chunks and redrawn attempts.',
            empty_or_terminal_at4='Keep first complete raw response; it counts as an arrived candidate even with empty commands or task_complete. Subsequent same4 polls do not re-enter.',
            negative_b='Possible because each branch independently had allowanceB. Mark shared_progress_cost_exceeded; never clamp remaining to0 and call it the intended target. Preserve all costs and original official outcomes; no midpoint-fit.',
            zero_b='Resource target mathematically valid; actual native MRO blocks the paid rawhead tool action with total_returned_decode_limit. Preserve this stop law and verify existing artifacts after stops; rewards may be0 or1, never fabricate zero.',
            deadline='Wait only until the common inherited deadline. Timed-out barrier is missing unless both complete snapshots were committed within that deadline.',
            background_processes='Waiting in the pre-tool hook pauses the agent coroutine, not the container/processes. Jobs/network/time may evolve during wait. Record arrival/release times and actual prefix context; do not claim quiescent/common midpoint state or provider-internal equality.'),
        snapshot_fields=['midpoint_heads/raw native response and context metadata','per-role full preceding public history and prompt/chat','initial branch used snapshot','current used/delta/limit/bmid','shared actual deadline and elapsed/wait times','deepcopy controller counters/pending/partial state','deepcopy actual HostConfig profiles','both actor stop and actual official verifier execution evidence'],
        semantics=['Two branches share the initial checkpoint but their midpoint public histories/states differ; do not call this same-state candidate ranking or cancel a common state offset.',
            'Both current raw responses are already charged before intervention; merely resetting caps to remaining without those deltas would change the target.',
            'Auxiliary two-tail labels still require collection-to-one-tail deployment transport and actual paid opportunity cost; budget identities alone do not certify gain.',
            'A middle4 intervention changes eventual initial-head outcomes. Initial0 records from this new protocol cannot be relabeled as the old unmodified guide continuation target.',
            'Current14rows and root frozen12 diagnostic remain untouched; no old outcomes are counterfactually truncated/reassigned.'],
        finite_budget_cases=cases,actual_b0_MRO_gate=b0_error,actual_gate_source=inspect.getfile(fixture._require_sampling_budget),actual_f8_numeric_feasibility_example=example)
    p=ROOT/'artifacts/midpoint_common_budget_collection_review_20261012.json';p.write_text(json.dumps(plan,indent=2)+'\n');print(json.dumps(dict(report=str(p),budget_cases=len(cases),b0_gate=b0_error,example=example)))
if __name__=='__main__':main()
