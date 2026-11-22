"""Exhaustive finite-grid MH audit; no actor, download, or model calls."""
import itertools,json,math,time
from pathlib import Path
import numpy as np
OUT=Path('/cpfs01/pnx/power_agent/artifacts/round23_finite_pool_mh_review_20261012')
def compositions(total,n):
 for x in itertools.product(range(1,total+1),repeat=n-1):
  last=total-sum(x)
  if last>0:yield np.array((*x,last),float)/total

def audit(n,grid,total,cs):
 vectors=np.array(list(itertools.product(grid,repeat=n)),float)
 dq=vectors[:,None,:]-vectors[:,:,None] # [Q,i,j] = Qj-Qi
 maxima=dict(one_step_identity_error=0.,stationary_identity_error=0.,stationary_invariance_error=0.,detailed_balance_error=0.,row_sum_error=0.,oracle_lower_bound_violation=0.,sup_error_lower_bound_violation=0.)
 counts=0;opposite=None
 for p in compositions(total,n):
  pp=p[:,None]*p[None,:];mean=vectors@p;var=(vectors*vectors)@p-mean*mean
  absmean=np.einsum('kij,ij->k',abs(dq),pp)
  for c in cs:
   for h in vectors:
    w=1+c*h;accept=np.minimum(1,w[None,:]/w[:,None]);P=p[None,:]*accept
    P[np.arange(n),np.arange(n)]+=1-P.sum(axis=1)
    after=p@P;gain=vectors@(after-p)
    dh=h[None,:]-h[:,None];den=1+c*np.maximum(h[:,None],h[None,:])
    identity=c/2*np.einsum('kij,ij->k',dq,pp*dh/den)
    pi=p*w/(p@w);stationary=vectors@(pi-p)
    covariance=(vectors*h)@p-mean*(p@h)
    stat_identity=c*covariance/(1+c*(p@h))
    delta=np.max(abs(vectors-h),axis=1)
    lower=c*var/(1+c)-c*delta*absmean
    maxima['one_step_identity_error']=max(maxima['one_step_identity_error'],float(abs(gain-identity).max()))
    maxima['stationary_identity_error']=max(maxima['stationary_identity_error'],float(abs(stationary-stat_identity).max()))
    maxima['stationary_invariance_error']=max(maxima['stationary_invariance_error'],float(abs(pi@P-pi).max()))
    flow=pi[:,None]*P
    maxima['detailed_balance_error']=max(maxima['detailed_balance_error'],float(abs(flow-flow.T).max()))
    maxima['row_sum_error']=max(maxima['row_sum_error'],float(abs(P.sum(axis=1)-1).max()))
    maxima['sup_error_lower_bound_violation']=max(maxima['sup_error_lower_bound_violation'],float((lower-gain).max()))
    matching=np.where(np.all(vectors==h,axis=1))[0][0]
    maxima['oracle_lower_bound_violation']=max(maxima['oracle_lower_bound_violation'],float(c*var[matching]/(1+c)-gain[matching]))
    if opposite is None:
     found=np.where((covariance>1e-10)&(gain < -1e-10))[0]
     if len(found):
      k=int(found[0]);opposite=dict(p=p.tolist(),Q=vectors[k].tolist(),Qhat=h.tolist(),c=c,covariance=float(covariance[k]),one_step_gain=float(gain[k]),stationary_gain=float(stationary[k]))
    counts+=len(vectors)
 return dict(n=n,grid=grid,positive_p_denominator=total,cs=cs,exhaustive_cases=counts,maxima=maxima,positive_covariance_negative_one_step_counterexample=opposite,passed=all(v<1e-12 for v in maxima.values()))
def calculation(p,q,h,c,anchor=None):
 p=np.array(p,float);q=np.array(q,float);h=np.array(h,float);w=1+c*h
 P=p[None,:]*np.minimum(1,w[None,:]/w[:,None]);P[np.arange(len(p)),np.arange(len(p))]+=1-P.sum(axis=1)
 anchor=p if anchor is None else np.array(anchor,float)
 return dict(reference_mean=float(p@q),anchor_mean=float(anchor@q),after_one_step=float(anchor@P@q),gain_vs_anchor=float(anchor@(P@q-q)),gain_formula_for_randomized_anchor=float(p@(P@q-q)),stationary_mean=float((p*w/(p@w))@q))
def main():
 start=time.monotonic();OUT.mkdir(exist_ok=True)
 rows=[audit(2,[0,.25,.5,.75,1],8,[0,.1,1,10,100]),audit(3,[0,.25,.5,.75,1],8,[0,.1,1,10,100]),audit(4,[0,.5,1],8,[0,.1,1,10,100])]
 zero_support=calculation([1,0],[0,1],[0,1],1)
 fixed=calculation([.5,.5],[.9,.1],[.9,.1],1,anchor=[1,0])
 paid=calculation([.5,.5],[.4,.6],[.4,.6],1);paid['full_budget_base']=.9;paid['gain_vs_full_budget_base']=paid['after_one_step']-.9
 counterexamples=[]
 for a,c in [(.25,10),(.499,.01)]:
  p=np.array([.25,.5,.25]);q=np.array([1,0,1]);h=np.array([0,a,1]);example=calculation(p,q,h,c)
  example.update(p=p.tolist(),Q=q.tolist(),Qhat=h.tolist(),c=c,covariance=float(p@(q*h)-(p@q)*(p@h)),mh_sign_threshold_c=(1-2*a)/(a*a));counterexamples.append(example)
 (OUT/'positive_covariance_negative_one_mh_counterexamples.json').write_text(json.dumps(counterexamples,indent=2)+'\n')
 out=dict(positive_covariance_negative_one_mh_counterexamples=counterexamples,passed=all(r['passed'] for r in rows),model_calls=0,actor_calls=0,downloads=0,exhaustive_cases=sum(r['exhaustive_cases'] for r in rows),elapsed_seconds=time.monotonic()-start,rows=rows,degenerate_support_example=zero_support,fixed_primary_counterexample=fixed,paid_resource_gap_counterexample=paid,correlated_I_J_counterexample={'p':[.5,.5],'Q':[0,1],'Qhat':[0,1],'c':1,'joint':'J=I almost surely; marginals both p','actual_gain':0,'incorrect_independent_pair_formula':.125},verification_scope='Exhaustive declared finite rational grids in floating point; algebraic proof supplies general claim, numerical cases are not empirical agent evidence')
 (OUT/'numerical_verification.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:v for k,v in out.items() if k!='rows'}));assert out['passed']
if __name__=='__main__':main()
