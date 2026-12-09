"""Constraint generation for a minimum Frobenius-norm, protected last-FFN edit.

Fix the final down projection's outputs at both taps of all control examples.
Each remaining raw or selector score difference is linear after removing the
common positive RMS denominator. Certify by full vocabulary scans and real BF16.
"""
from pathlib import Path
import time,sys
import numpy as np
from scipy.optimize import minimize
import torch
import solve as sv
import experiment as e


class Problem:
    def __init__(self,m,b,n,mode):
        ix=torch.arange(n,device='cuda')
        fixed=ix[ix%3==2]
        active=ix[ix%3!=2]
        self.y=b['target'][active]
        self.table=m.lm_head.bound_weight().float()
        sc=m.candidate_selector
        self.P=sc.hidden_projection.weight.float()
        self.pred=sc.predecessor_codebook[b['prev'][active]].float()
        self.succ=sc.successor_codebook.float()
        self.mode=mode
        self.w=b['w'].double()
        u=b['u'][:n,:2].double()
        guard=torch.nn.functional.normalize(u[fixed].flatten(0,1))
        free=u[active].flatten(0,1)
        rg=guard@guard.T
        remove=torch.linalg.solve(rg,guard@free.T).T@guard
        self.u=(free-remove).view(len(active),2,-1)
        self.guard=guard
        self.gram=self.u.flatten(0,1)@self.u.flatten(0,1).T
        r=sv.residual(b,self.w,n)[active]
        scale=b['gamma'].double()[None]/(r.square().mean(1,keepdim=True)+1e-6).sqrt()
        self.h=r*scale
        self.c=b['c'][active].double().flip(1)*scale[:,None]
        self.base_target=self.table[self.y]
        self.idx=torch.arange(len(active),device='cuda')

    def scores(self,h,selection):
        x=h.float()
        raw=x@self.table.T
        if selection:raw.addmm_((x@self.P.T)*self.pred,self.succ.T)
        truth=raw[self.idx,self.y].clone()
        raw[self.idx,self.y]=-torch.inf
        wrong=raw.max(1)
        return truth-wrong.values,wrong.indices

    def scan(self,delta,margin):
        h=self.h+((self.u@delta.T)*self.c).sum(1)
        new=[]
        gaps={}
        for selector in range(1+(self.mode=='joint')):
            gap,ids=self.scores(h,selector)
            select=(gap < margin-2.e-4)
            gaps[str(selector)]=[float(gap.min()),int(select.sum())]
            new.extend((i,j,selector) for i,j in zip(self.idx[select].tolist(),ids[select].tolist()))
        return new,gaps

    def active_matrix(self,keys,margin):
        i,j,kind=torch.tensor(keys,device='cuda').T
        a=(self.base_target[i]-self.table[j]).double()
        if kind.any():
            z=kind.bool()
            context=self.pred[i[z]]*(self.succ[self.y[i[z]]]-self.succ[j[z]])
            a[z]+=context.double()@self.P.double()
        rhs=margin-(self.h[i]*a).sum(1)
        x=a[:,None]*self.c[i]
        norm=(x.square().sum(2)*self.gram.diagonal().reshape(-1,2)[i]).sum(1)
        norm+=2*(x[:,0]*x[:,1]).sum(1)*self.gram[2*i,2*i+1]
        norm=norm.sqrt().clamp_min(1.e-14)
        # Normalize constraints to near unit diagonal. One common scale for the dual.
        x=x/norm[:,None,None]
        K=torch.zeros((len(keys),len(keys)),dtype=torch.float64,device='cuda')
        for p in (0,1):
            for q in (0,1):
                K+=(x[:,p]@x[:,q].T)*self.gram[(2*i+p)[:,None],(2*i+q)[None,:]]
        assert (K.diagonal()-1).abs().max()<1e-7
        return K,rhs/norm,x,i

    def solve(self,margin,limit=40):
        delta=torch.zeros_like(self.w)
        log=[]
        alpha={}
        lower=0.
        for iteration in range(limit):
            fresh,gaps=self.scan(delta,margin)
            entry=dict(iteration=iteration,active=len(alpha),violations=gaps,
                       primal_if_feasible=float(delta.square().sum()/2),dual=lower)
            log.append(entry)
            if iteration%4==0:print('separation',iteration,len(alpha),gaps,flush=True)
            if not fresh:break
            keys=list(dict.fromkeys([*alpha,*fresh]))
            K,b,x,i=self.active_matrix(keys,margin)
            scale=float(b.abs().max())
            y0=np.asarray([alpha.get(k,0.)/scale for k in keys])
            A=K.cpu().numpy()
            target=b.cpu().numpy()/scale
            def func(y):
                d=A@y
                return .5*(y@d)-target@y,d-target
            fit=minimize(func,y0,jac=True,bounds=[(0,None)]*len(keys),method='L-BFGS-B',
                  options=dict(gtol=2.e-10,ftol=1.e-15,maxiter=500,maxcor=20))
            multipliers=torch.as_tensor(fit.x*scale,device='cuda')
            lower=float(-fit.fun*scale*scale)
            alpha={k:v*scale for k,v in zip(keys,fit.x) if v>1e-11}
            entry.update(iter=int(fit.nit),success=bool(fit.success))
            Arows=torch.zeros((*self.u.shape[:2],2048),device='cuda',dtype=torch.float64)
            Arows.index_add_(0,i,x*multipliers[:,None,None])
            delta=Arows.flatten(0,1).T@self.u.flatten(0,1)
        fresh,gaps=self.scan(delta,margin)
        primal=float(delta.square().sum()/2)
        out=dict(relative_w=float(delta.norm()/self.w.norm()),max_increment=float(delta.abs().max()),
                 max_protected=float((delta@self.guard.T).abs().max()),full_scan=gaps,
                 dual=lower,objective=primal,relative_dual_gap=(primal-lower)/max(primal,1e-20),
                 converged=not fresh,log=log,bf16_changed=float(((self.w+delta).bfloat16()!=self.w.bfloat16()).float().mean()))
        return self.w+delta,out

@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    b,m=sv.checked()
    rows,index=e.bank()
    for arg in args:
        mode,size,mg=arg.split('-')
        assert mode in ['raw','joint']
        n=int(size)
        assert n in (36,144,576)
        start=time.monotonic()
        prob=Problem(m,b,n,mode)
        w,stats=prob.solve(float(mg))
        print('QPs',arg,stats['converged'],stats['relative_dual_gap'],stats['full_scan'],flush=True)
        sv.commit('margin-'+arg,b,m,n,w,stats,dict(margin=float(mg),mode=mode,script=e.sha(Path(__file__))),rows,index)
        print('seconds',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':run(sys.argv[1:])
