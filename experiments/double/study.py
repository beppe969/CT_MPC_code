"""Double integrator experiment. Run python study.py to rebuild all results.
Calibration and test episodes start with zero error. Results are written to
outputs/double/ (or $CTMPC_OUT/double).
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
from pathlib import Path
import json
import math
import platform
import warnings
from time import perf_counter
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix
from scipy.stats import beta, t as student
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(os.environ.get("CTMPC_OUT", Path(__file__).resolve().parents[2] / "outputs")) / "double"
OUT.mkdir(parents=True, exist_ok=True)
ROOT = OUT
A = np.array([[1., 1.], [0., 1.]])
B = np.array([.5, 1.])
K = np.array([-.593, -1.121])
KF = np.array([-1., -1.5])
AK = A + np.outer(B, K)
AF = A + np.outer(B, KF)
X = np.array([5., 2.5])
U = 1.2
H, T, N, R, NTEST, NROLL = 15, 35, 2500, 100, 80000, 80
EPS, BETA = .05, .05
GRID = np.array([(p,v) for p in np.linspace(-5,5,25) for v in np.linspace(-2.5,2.5,19)])
RHO = [0., .3, .6, .85, .95]
POWER = np.stack([np.linalg.matrix_power(AK, i) for i in range(H)])
FSTATE = np.vstack((np.eye(2), -np.eye(2)))
FINPUT = np.stack((KF, -KF))
FBASE = np.vstack((FSTATE, FINPUT))
TIMES, GEOM, CHECKS = [], [], []
warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options detected.*")
def lp(c, **kw):
    return linprog(c, method="highs", options={"threads":1}, **kw)

def timed(rho, method, stage, fn, count=7):
    out = None
    for i in range(count):
        start = perf_counter()
        out = fn()
        TIMES.append(dict(rho=rho,method=method,stage=stage,rep=i,ms=1000*(perf_counter()-start)))
    return out

def disturbances(num, steps, rho, seed):
    rng = np.random.default_rng(seed)
    common = rng.standard_t(4,(num,1))/np.sqrt(2.)
    local = rng.standard_t(4,(num,steps))/np.sqrt(2.)
    shocks = np.sqrt(rho)*common + np.sqrt(1.-rho)*local
    noise = rng.normal(size=(num,steps,2))
    return shocks[:,:,None]*[.075,.045]+noise*[.020,.024]

def errors(w, e0=0.):
    e = np.broadcast_to(e0, (len(w),2)).copy()
    out = np.empty_like(w)
    for j in range(w.shape[1]):
        e = e@AK.T + w[:,j]
        out[:,j] = e
    return out

def rank(v,k):
    return np.partition(v,k-1,axis=0)[k-1]
def boxscore(paths, template):
    return np.max(np.abs(paths)/template,axis=(1,2))
def close(a):
    b = a.copy()
    for j in range(1,H):
        b[j] = np.maximum(b[j], b[j-1]+abs(POWER[j])@b[0])
    return b
def shift_residual(b):
    prev=np.vstack((np.zeros(2),b[:-1]))
    return float(np.max(prev+abs(POWER)@b[0]-b))

def fit_shape(a,E):
    best, best_score, best_pair = None, np.inf, None
    for first in (.6,.8,1.,1.25,1.6):
        for velocity in (.6,.8,1.,1.25,1.6):
            shape=a.copy()
            shape[0] *= first
            shape[:,1] *= velocity
            b=close(shape)
            val=rank(boxscore(E,b),N-R)*np.sum(b[:-1]@abs(K))
            if val<best_score:
                best, best_score, best_pair=b,val,(first,velocity)
    return best,best_pair

def ell_fit(E):
    mu = E.mean(axis=0)
    cov=np.stack([np.cov(E[:,j].T)+1e-10*np.eye(2) for j in range(E.shape[1])])
    return mu,cov,np.linalg.inv(cov)
def ellscore(E,mu,inv):
    d=E-mu
    return np.sqrt(np.max(np.einsum("bti,tij,btj->bt",d,inv,d,optimize=True),axis=1))
def ell_support(mu,cov,q,dirs):
    return mu@dirs.T+q*np.sqrt(np.einsum("fi,tij,fj->tf",dirs,cov,dirs))
def cp_interval(x,n):
    lo = beta.ppf(.025,x,n-x+1) if x>0 else 0.
    hi = beta.ppf(.975,x+1,n-x) if x<n else 1.
    return lo,hi

def box_metrics(rho, method, stage, b, paths, q=np.nan):
    count=np.count_nonzero(boxscore(paths,b)>1+1e-12)
    lo,hi=cp_interval(count,len(paths))
    return dict(rho=rho,method=method,geometry=stage,scale=q,test_n=len(paths),escapes=count,
                risk=count/len(paths),risk_lo=lo,risk_hi=hi,width=b.sum(),
                area=4*np.mean(np.prod(b,axis=1)),input_slack=U-np.max(b[:-1]@abs(K)),shift_res=shift_residual(b))

def terminal(b=None, state_support=None, input_support=None):
    if b is not None:
        reach=POWER[-1]
        def hD(dirs): return abs(dirs@reach)@b[0]
        gstate=np.tile(X,2)-np.maximum(abs(FSTATE)@b[-1],abs(FSTATE)@b[-2]+hD(FSTATE))
        ginput=U-abs(K)@b[-2]-hD(FINPUT)
    else:
        def hD(dirs): return np.zeros(len(dirs))
        gstate=np.tile(X,2)-state_support.max(axis=0)
        ginput=U-input_support.max(axis=0)
    gbase=np.r_[gstate,ginput]
    F=np.vstack((FBASE,FBASE@AF))
    g=np.r_[gbase,gbase-hD(FBASE@AF)]
    return F,g,hD

def verify(b=None, xs=None, us=None):
    F,g,hD=terminal(b,xs,us)
    origin_margin=g.min()
    feasible=lp([0.,0.],A_ub=F,b_ub=g,bounds=[(None,None)]*2).success
    slack = U-(np.max(b[:-1]@abs(K)) if b is not None else np.max(us))
    shift=shift_residual(b) if b is not None else np.nan
    d=dict(shift_res=shift,term_min_rhs=origin_margin,term_nonempty=feasible, input_slack=slack)
    if not feasible:
        d["admissible"]=False
        return d
    def sup(dirs):
        return np.array([-lp(-f,A_ub=F,b_ub=g,bounds=[(None,None)]*2).fun for f in dirs])
    if b is not None:
        d.update(term_final=np.max(sup(FSTATE)+abs(FSTATE)@b[-1]-np.tile(X,2)),
                 term_state=np.max(sup(FSTATE)+hD(FSTATE)+abs(FSTATE)@b[-2]-np.tile(X,2)),
                 term_input=np.max(sup(FINPUT)+hD(FINPUT)+abs(K)@b[-2]-U))
    else:
        d.update(term_final=np.max(sup(FSTATE)+np.max(xs,axis=0)-np.tile(X,2)),
                 term_input=np.max(sup(FINPUT)+np.max(us,axis=0)-U))
    d.update(term_inv=np.max(sup(F@AF)+hD(F@AF)-g))
    resid=[v for key,v in d.items() if key in ("term_final","term_state","term_inv","term_input")]
    d["admissible"]=(max(resid)<=1e-8 and (b is None or shift<=1e-8) and slack>0)
    return d

def calibration(rho):
    steps=H
    E,C,V=[errors(disturbances(n,steps,rho,seed+int(100*rho))) for n,seed in ((N,50),(N,100),(NTEST,200))]
    a=timed(rho,"shared","tuning",lambda:rank(np.abs(E),math.ceil((N+1)*.75))+1e-12)
    pre=timed(rho,"pre","closure",lambda:close(a))
    fit,pair=timed(rho,"fit","template_search",lambda:fit_shape(a,E))
    boxes={}
    for method,shape in (("post",a),("pre",pre),("fit",fit)):
        s=timed(rho,method,"score",lambda: boxscore(C,shape))
        q=timed(rho,method,"rank",lambda:rank(s,N-R))
        raw=q*shape
        if method=="post":
            GEOM.append(box_metrics(rho,method,"raw",raw,V,q))
            b=timed(rho,method,"closure",lambda:close(raw))
        else:
            b=raw
        boxes[method]=b
        row=box_metrics(rho,method,"implemented",b,V,q)
        if method=="fit":row.update(first_factor=pair[0],velocity_factor=pair[1])
        GEOM.append(row)
    mu,cov,inv=timed(rho,"ell","tuning",lambda:ell_fit(E))
    s=timed(rho,"ell","score",lambda:ellscore(C,mu,inv))
    test_scores=ellscore(V,mu,inv)
    for method,k in (("ell_marg",math.ceil((N+1)*(1-EPS))),("ell_pac",N-R)):
        q=timed(rho,method,"rank",lambda:rank(s,k))
        b=abs(mu)+q*np.sqrt(np.diagonal(cov,axis1=1,axis2=2))
        ellrisk=int(np.count_nonzero(test_scores>q))
        lo,hi=cp_interval(ellrisk,len(V))
        GEOM.append(dict(rho=rho,method=method,geometry="exact_ellipsoid",scale=q,test_n=len(V),escapes=ellrisk,
                         risk=ellrisk/len(V),risk_lo=lo,risk_hi=hi,width=b.sum(),area=np.pi*q*q*np.sqrt(np.linalg.det(cov)).mean(),
                         input_slack=U-np.max(ell_support(mu,cov,q,np.stack((K,-K)))[:-1])))
        GEOM.append(box_metrics(rho,method,"outer_box",b,V,q))
        boxes[method]=timed(rho,method,"closure",lambda:close(b))
        GEOM.append(box_metrics(rho,method,"implemented",boxes[method],V,q))
    for method,k in (("bonf",math.ceil((N+1)*(1-EPS/(2*H)))),("envelope",N)):
        raw=timed(rho,method,"coordinate_ranks",lambda:rank(abs(C),k))
        GEOM.append(box_metrics(rho,method,"raw",raw,V))
        boxes[method]=timed(rho,method,"closure",lambda:close(raw))
        GEOM.append(box_metrics(rho,method,"implemented",boxes[method],V))
    assert np.all(boxes["pre"]<=boxes["post"]+1e-12)
    eligible={}
    for m,b in boxes.items():
        checks=timed(rho,m,"terminal_verification",lambda:verify(b),3)
        CHECKS.append(dict(rho=rho,method=m,**checks))
        if checks["admissible"]:eligible[m]=b
    return eligible,fit

def window_score(w, shape):
    """Overlapping zero-reset windows; columns index mission start k, rows episodes."""
    n=len(w)
    e=np.zeros((n,T,2))
    s=np.zeros(n)
    for j in range(H):
        e=e@AK.T+w[:,j:j+T]
        s=np.maximum(s,np.max(abs(e)/shape[j],axis=(1,2)))
    return s

def applied_mission_score(w,shape):
    """Bounding the applied transition at every update needs only its first-section error."""
    return np.max(abs(w[:,:T])/shape[0],axis=(1,2))

def mission(rho,shape):
    steps=T+H-1
    wfit,wcal=[disturbances(N,steps,rho,i) for i in (4101,4102)]
    mu,cov,inv=timed(rho,"native","tuning",lambda:ell_fit(errors(wfit)))
    Ecal=errors(wcal)
    sc=timed(rho,"native","score",lambda:ellscore(Ecal,mu,inv))
    sm=timed(rho,"mission_fit","score",lambda:window_score(wcal,shape))
    q=timed(rho,"mission_fit","rank",lambda:rank(sm,N-R))
    b=q*shape
    metrics = timed(rho,"mission_fit","terminal_verification",lambda:verify(b),3)
    CHECKS.append(dict(rho=rho,method="mission_fit",**metrics))
    sa=timed(rho,"applied_mission","score",lambda:applied_mission_score(wcal,shape))
    qa=timed(rho,"applied_mission","rank",lambda:rank(sa,N-R))
    ba=qa*shape
    check_a=timed(rho,"applied_mission","terminal_verification",lambda:verify(ba),3)
    CHECKS.append(dict(rho=rho,method="applied_mission",**check_a))
    s1=[];s2=[];s3=[]
    for j in range(20):
        w=disturbances(1000,steps,rho,4200+j)
        s1.extend(window_score(w,shape))
        s2.extend(ellscore(errors(w),mu,inv))
        s3.extend(applied_mission_score(w,shape))
    mission_rows=[]
    def save(method, scores, scale):
        n=len(scores);x=int(np.count_nonzero(np.asarray(scores)>scale))
        lo,hi=cp_interval(x,n)
        mission_rows.append(dict(method=method,test_n=n,escapes=x,scale=scale,risk=x/n,risk_lo=lo,risk_hi=hi))
    save("mission_fit",s1,q)
    mission_rows[-1].update(width=b.sum(),area=4*np.prod(b,axis=1).mean())
    save("applied_mission",s3,qa)
    mission_rows[-1].update(width=ba.sum(),area=4*np.prod(ba,axis=1).mean())
    design={}
    if metrics["admissible"]:design["mission_fit"]=b
    for m,k in (("native_pac",N-R),("native_marg",math.ceil((N+1)*(1-EPS)))):
        qell=timed(rho,m,"rank",lambda:rank(sc,k))
        xs=ell_support(mu,cov,qell,FSTATE)
        us=ell_support(mu,cov,qell,np.stack((K,-K)))
        vals=timed(rho,m,"terminal_verification",lambda:verify(None,xs,us),3)
        CHECKS.append(dict(rho=rho,method=m,**vals))
        if vals["admissible"]:design[m]=(xs,us)
        save(m,s2,qell)
    pd.DataFrame(mission_rows).to_csv(ROOT/"missions.csv",index=False)
    return design

class Controller:
    """Condensed linear program. Constraints depend on z; the cost can depend on e."""
    def __init__(self, design, cost_samples=1):
        self.native=isinstance(design,tuple)
        self.cost_samples=cost_samples
        if self.native:
            xs,us=design
            self.xs=np.vstack((np.zeros(4),xs))
            self.us=np.vstack((np.zeros(2),us))
            F,g,_=terminal(None,xs,us)
        else:
            b=design
            self.xs=np.vstack((np.zeros(4),np.column_stack((b,b))))
            self.us=np.vstack((np.zeros(2),np.repeat((b@abs(K))[:,None],2,axis=1)))
            F,g,_=terminal(b)
        X0=np.empty((H+1,2,2))
        M=np.zeros((H+1,2,H))
        X0[0]=np.eye(2)
        for j in range(H):
            X0[j+1]=A@X0[j]
            M[j+1]=A@M[j];M[j+1,:,j]=B
        # Express each stage/terminal state cost as weighted absolute linear forms.
        # V_f(x)=ell(x,Kf*x)+ell(Af*x,Kf*Af*x), since Af^2=0.
        terminal_dirs=np.vstack((np.eye(2), KF, AF, KF@AF))
        weights=np.r_[np.tile([1.,.25],H-1),np.full(H,.05),1.,.25,.05,1.,.25,.05]
        cm=np.vstack((M[1:H].reshape(-1,H),np.eye(H),terminal_dirs@M[H]))
        self.cx=np.vstack((X0[1:H].reshape(-1,2),np.zeros((H,2)),terminal_dirs@X0[H]))
        self.term_dirs=terminal_dirs
        if cost_samples > 1:
            cm=np.tile(cm,(cost_samples,1))
            weights=np.tile(weights,cost_samples)/cost_samples
        self.c=np.r_[np.zeros(H),weights]
        nhard=4*H+len(g)
        state_m=(FSTATE@M[1:]).reshape(4*H,H)
        state_x=(FSTATE@X0[1:]).reshape(4*H,2)
        hard_m=np.vstack((state_m,F@M[H]))
        self.hard_x=np.vstack((state_x,F@X0[H]))
        self.g=g
        cols=len(weights)
        self.matrix=csr_matrix(np.block([[hard_m,np.zeros((nhard,cols))],
                                        [cm,-np.eye(cols)],[-cm,-np.eye(cols)]]))
        self.bounds=np.zeros((len(self.c),2))
        self.bounds[H:,1]=np.inf
        self.state_bounds=np.tile(X,2)
    def solve(self,z,k=0,offsets=None):
        first=k if self.native else 0
        if np.any(FSTATE@z>self.state_bounds-self.xs[first]+1e-8):
            return None
        xrhs=self.state_bounds-self.xs[first+1:first+H+1]
        hard=np.r_[xrhs.ravel(),self.g]-self.hard_x@z
        shift=np.tile(self.cx@z,self.cost_samples)
        if offsets is not None:
            shift+=np.column_stack((offsets[:,1:H].reshape(self.cost_samples,-1),
                                    offsets[:,:H]@K,offsets[:,H]@self.term_dirs.T)).ravel()
        rhs=np.r_[hard,-shift,shift]
        self.bounds[:H,0]=-U+self.us[first:first+H,1]
        self.bounds[:H,1]=U-self.us[first:first+H,0]
        res=lp(self.c,A_ub=self.matrix,b_ub=rhs,bounds=self.bounds)
        if not res.success:
            if res.status!=2: raise RuntimeError(res.message)
            return None
        return res.x[0]

def complete_risk(x,u):
    return np.any(abs(x)>X+1e-7) or (abs(u)>U+1e-7 if u is not None else False)

def online(design):
    gridrows=[];rolls=[];speed=[]
    for method,item in design.items():
        print("Online",method,flush=True)
        num_cost_paths=8 if method=="native_pac_8" else 1
        mpc=Controller(item,num_cost_paths)
        for p,v in GRID:
            ok=mpc.solve(np.array([p,v])) is not None
            gridrows.append(dict(method=method,p=p,v=v,feasible=ok))
        for rep in range(NROLL):
            x=np.array([4.8,.3]);z=x.copy()
            w=disturbances(1,T,.85,9000+rep)[0]
            # Common cost scenarios for both native ranks; independent of plant noise.
            if mpc.native:
                horizon_noise=np.stack([disturbances(T,H,.85,19000+rep+1000*j)
                                        for j in range(num_cost_paths)])
            cost=0.;violated=False;completed=0
            for k in range(T):
                e=x-z
                offsets=None
                if mpc.native:
                    offset_paths=errors(horizon_noise[:,k],e)
                    initial=np.broadcast_to(e,(num_cost_paths,1,2))
                    offsets=np.concatenate((initial,offset_paths),axis=1)
                start=perf_counter()
                vmpc=mpc.solve(z,k,offsets)
                speed.append(dict(method=method,rep=rep,k=k,ms=1000*(perf_counter()-start)))
                if vmpc is None:break
                u=vmpc+K@e if mpc.native else vmpc
                cost+=x[0]**2+.2*x[1]**2+.05*u*u
                z=A@z+B*vmpc
                x=A@x+B*u+w[k]
                if not mpc.native:z=x.copy()
                violated=violated or complete_risk(x,u)
                completed+=1
            endpoint_failure = np.nan
            if completed == T and not mpc.native:
                endpoint_failure = int(mpc.solve(x) is None)
            rolls.append(dict(method=method,rep=rep,completed=completed,violation=int(violated),
                              endpoint_failure=endpoint_failure,
                              solve_failure=int(completed<T),cost=cost if completed==T else np.nan))
    df=pd.DataFrame(rolls)
    df.to_csv(ROOT/"rollouts.csv",index=False)
    grid=pd.DataFrame(gridrows)
    grid.to_csv(ROOT/"grid.csv",index=False)
    pd.DataFrame(speed).to_csv(ROOT/"solves.csv",index=False)
    base=df[df.method=="pre"].set_index("rep").cost
    rows=[]
    for method,g in df.groupby("method",sort=False):
        diffs=(g.set_index("rep").cost-base).dropna()
        n=len(diffs)
        mean=diffs.mean();half=student.ppf(.975,n-1)*diffs.std()/np.sqrt(n) if n>1 else np.nan
        failure=(g.solve_failure.astype(bool) | g.violation.astype(bool)
                 | g.endpoint_failure.fillna(0).astype(bool)).sum()

        rows.append(dict(method=method,grid=grid[grid.method==method].feasible.sum(),replicates=len(g),
                         fail_or_viol=failure,fail_upper_onesided=beta.ppf(.95,failure+1,len(g)-failure) if failure<len(g) else 1.,
                         mean_complete_cost=g.cost.mean(),paired_n=n,paired_mean=mean,paired_lo=mean-half,paired_hi=mean+half))
    pd.DataFrame(rows).to_csv(ROOT/"online_summary.csv",index=False)

def figure(df):
    configurations = [
        ("Trajectory box", [
            ("post", "raw", "Raw", ":"),
            ("post", "implemented", "Close after", "--"),
            ("pre", "implemented", "Close before", "-")]),
        ("Ellipsoid, PAC rank", [
            ("ell_pac", "exact_ellipsoid", "Exact ellipsoid", ":"),
            ("ell_pac", "outer_box", "Outer box", "--"),
            ("ell_pac", "implemented", "Closed box", "-")]),
        ("Bonferroni", [
            ("bonf", "raw", "Raw", ":"),
            ("bonf", "implemented", "Closed box", "-")])]
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans"})
    palette = [("#597caa","o"),("#18375c","s"),("#124db3","D")]
    fig,axes=plt.subplots(2,3,figsize=(6.9,3.15),sharex=True,sharey="row")
    for col,(title,series) in enumerate(configurations):
        for (m,g,label,ls),(ink,marker) in zip(series,palette):
            sub=df[(df.method==m)&(df.geometry==g)]
            for row,(key,factor) in enumerate((("width",1),("risk",100))):
                axes[row,col].plot(sub.rho,sub[key]*factor,ls,color=ink,
                                   marker=marker,ms=3,label=label)
        axes[0,col].set_title(title,fontsize=9,pad=4)
        axes[0,col].legend(loc="upper left",fontsize=6.6,frameon=False,handlelength=2.5)
        axes[1,col].set_xlabel(r"Dependence $\rho$",fontsize=8)
    axes[0,0].set_ylim(7,35)
    axes[0,0].set_ylabel("Sum of half-widths",fontsize=8)
    axes[1,0].set_ylabel("Test escapes (%)",fontsize=8)
    axes[1,0].set_ylim(-.15,5.65)
    for ax in axes.flat:
        ax.set_xticks(RHO,labels=["0",".3",".6",".85",".95"])
        ax.tick_params(labelsize=7)
        ax.spines[["right","top"]].set_visible(False)
    fig.subplots_adjust(left=.083,right=.985,top=.92,bottom=.14,wspace=.14,hspace=.16)
    fig.savefig(ROOT/"double_sweep.pdf")
    plt.close(fig)

def main():
    rho_design=None
    for rho in RHO:
        print("Calibration",rho,flush=True)
        boxes,fit=calibration(rho)
        if rho==.85:
            rho_design=boxes
            rho_design.update(mission(rho,fit))
    geom=pd.DataFrame(GEOM)
    geom.to_csv(ROOT/"geometry.csv",index=False)
    pd.DataFrame(CHECKS).to_csv(ROOT/"admissibility.csv",index=False)
    pd.DataFrame(TIMES).to_csv(ROOT/"offline_ms.csv",index=False)
    figure(geom)
    # The eight-forecast sensitivity uses exactly the native PAC constraints.
    rho_design["native_pac_8"]=rho_design["native_pac"]
    online(rho_design)
    cpu=next((s.split(":",1)[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),"unknown") if Path("/proc/cpuinfo").exists() else platform.processor()
    meta=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,cpu=cpu,solver="HiGHS via scipy.optimize.linprog, one thread",calibration=N,tuning=N,horizon=H,mission_steps=T,rollouts=NROLL,test=NTEST,mission_test=20000,confidence=1-BETA,discard=R,pac=beta.ppf(1-BETA,R+1,N-R),marginal_rank=math.ceil((N+1)*(1-EPS)),rho=RHO,online_seed0=9000)
    (ROOT/"settings.json").write_text(json.dumps(meta,indent=2)+"\n")

if __name__=="__main__":
    main()
