"""Small exact-integer/clock review of prospective midpoint collector; no actors."""
import json
from pathlib import Path
OUT=Path('/cpfs01/pnx/power_agent/artifacts/round24_midpoint_common_budget_review_20261012')
def row(L,P,CX,CY,O,dx,dy,tail):
 b0=L-P-CX-CY-O;M=b0//2;mid=b0-dx-dy
 used=[P+CX+dx,P+CY+dy]
 return dict(L=L,P=P,CX=CX,CY=CY,O_reserved_total=O,b0=b0,M=M,dX=dx,dY=dy,bMid=mid,bridge_caps_respected=0<=dx<=M and 0<=dy<=M,midpoint_eligible=0<=dx<=M and 0<=dy<=M and mid>0,branch_used=used,branch_absolute_limit=[u+mid for u in used],single_selected_tail=tail,single_tail_total=P+CX+CY+O+dx+dy+tail,aux_two_tails_total_if_each_uses_bMid=P+CX+CY+O+dx+dy+2*max(0,mid),single_tail_budget_safe=0<=tail<=mid and P+CX+CY+O+dx+dy+tail<=L)
def main():
 cases=[row(8192,0,500,614,0,3500,2681,897),row(8192,0,500,614,0,3809,2681,588),row(131072,100,2000,3000,20,10000,12000,103952),row(8192,0,1,1,0,4095,4095,0),row(8192,1,1,1,0,4094,4094,1)]
 assert cases[0]['single_tail_budget_safe'] and cases[0]['midpoint_eligible']
 assert not cases[1]['midpoint_eligible'] and cases[1]['bMid']==588
 assert cases[2]['single_tail_budget_safe'] and cases[2]['midpoint_eligible']
 assert cases[3]['bridge_caps_respected'] and cases[3]['bMid']==0 and not cases[3]['midpoint_eligible']
 assert cases[4]['bridge_caps_respected'] and cases[4]['bMid']==1 and cases[4]['single_tail_budget_safe']
 partial=dict(bridge_M=3539,returned_new_chunks=[1000,1500,1039],actual_charged_bridge_tokens=3539,complete_response=False,next_token_allowance=0,label=None,status='missing_bridge_cap_in_partial_response')
 deadline=dict(inherited_absolute_deadline=600,first_arrival=590,second_arrival=599,bookkeeping_complete=600.2,wrong_remaining_seconds_from_first_arrival=10,actual_commit_remaining_seconds=0,valid_common_deadline=False,label=None,status='missing_midpoint_deadline')
 terminal=dict(public_raw_task_complete=True,native_pending_before=False,native_pending_after=True,native_terminal_after=False,eligible_absorbing_terminal=False,note='Native two-step confirmation required; conservative new stratum still makes pre-K4 native terminal missing')
 waiting=dict(first_branch_actor_stop=200,public_background_write_at=205,peer_actor_stop=210,solo_verifier_at=201,paired_verifier_after_both_stop=211,solo_outcome=0,paired_outcome=1,note='Verifiers can both execute correctly yet observe different autonomous environment states. Must specify same waiting/grading law, or establish reward-state invariance.')
 output=dict(passed=True,model_calls=0,actor_calls=0,downloads=0,cases=cases,partial_cap_failure=partial,deadline_failure=deadline,native_pending_not_terminal=terminal,paired_vs_solo_grading_schedule_counterexample=waiting,scope='Prospective bounded collector design only. The reported f8 b0=7078,dX=3809,dY=2681 are supplied review inputs; CX500/CY614 is an illustrative decomposition, not actual ledger readback. The reported dX exceeds M so no retrospective new-law label is valid.')
 OUT.mkdir(exist_ok=True);(OUT/'arithmetic_and_timing_checks.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output))
if __name__=='__main__':main()
