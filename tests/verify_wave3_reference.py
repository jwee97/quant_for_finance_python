"""Fresh numpy-only reference implementations and planted pipelines written by the independent Wave 3 verifier (not copied from src)."""
from __future__ import annotations
import math
import numpy as np
from scipy import stats

def autocov(d, k, center=True):
    n=len(d); c=d-d.mean() if center else d
    return float(c[k:]@c[:n-k])/n if k>0 else float(c@c)/n

def w_bartlett(k,S): return max(0.0,1-k/S)
def w_parzen(k,S):
    z=k/S
    return 1-6*z*z+6*z**3 if z<=0.5 else (2*(1-z)**3 if z<=1 else 0.0)
def w_qs(k,S):
    x=6*math.pi*(k/S)/5
    return 25/(12*math.pi**2*(k/S)**2)*(math.sin(x)/x-math.cos(x))

def lrv(d, kernel, L, center=True):
    """L: Newey-West integer lag (rect: k<=L; bartlett/parzen: S=L+1; qs: S=L)."""
    n=len(d); v=autocov(d,0,center)
    if kernel=="rectangular": ks=range(1,L+1); w=lambda k:1.0
    elif kernel=="bartlett": ks=range(1,n); w=lambda k:w_bartlett(k,L+1)
    elif kernel=="parzen": ks=range(1,n); w=lambda k:w_parzen(k,L+1)
    else: ks=range(1,n); w=lambda k:w_qs(k,L)
    for k in ks:
        wk=w(k)
        if wk!=0: v+=2*wk*autocov(d,k,center)
    return v

def dm(a,b,h=1,kernel="rectangular",L=None,hln=True,alt="two-sided"):
    d=np.asarray(a,float)-np.asarray(b,float); n=len(d)
    L=h-1 if L is None else L
    v=lrv(d,kernel,L)
    if kernel=='rectangular' and v<=0 and L>0: v=lrv(d,'bartlett',L)
    raw=d.mean()/math.sqrt(v/n)
    f=math.sqrt((n+1-2*h+h*(h-1)/n)/n) if hln else 1.0
    s=raw*f
    dist=stats.t(n-1) if hln else stats.norm
    p={"two-sided":2*dist.sf(abs(s)),"greater":dist.sf(s),"less":dist.cdf(s)}[alt]
    return s,raw,p,v

def cw(y,f1,f2,h=1,kernel="rectangular",dist="normal"):
    y,f1,f2=map(lambda x:np.asarray(x,float),(y,f1,f2)); n=len(y)
    f=(y-f1)**2-((y-f2)**2-(f1-f2)**2)
    v=lrv(f,kernel,h-1); s=f.mean()/math.sqrt(v/n)
    p=stats.norm.sf(s) if dist=="normal" else stats.t.sf(s,n-1)
    return s,p

def gw(a,b,H,h=1,kernel="bartlett",center=False):
    d=np.asarray(a,float)-np.asarray(b,float); n=len(d)
    H=np.asarray(H,float); H=H[:,None] if H.ndim==1 else H
    z=H*d[:,None]; q=z.shape[1]; zb=z.mean(0)
    zc=z-zb if center else z
    L=h-1
    Om=zc.T@zc/n
    for k in range(1,n):
        if kernel=="bartlett": wk=w_bartlett(k,L+1)
        elif kernel=="rectangular": wk=1.0 if k<=L else 0.0
        elif kernel=="parzen": wk=w_parzen(k,L+1)
        else: wk=w_qs(k,L) if L>0 else float('nan')
        if wk==0: continue
        G=zc[k:].T@zc[:-k]/n
        Om+=wk*(G+G.T)
    W=n*zb@np.linalg.solve(Om,zb)
    return W, stats.chi2.sf(W,q)

def mcs_ref(L, boot, alpha, stat):
    """Own HLN MCS from loss matrix L (n x m) and bootstrap column means boot (B x m). Returns members idx, pvals."""
    n,m=L.shape; mu=L.mean(0); alive=list(range(m)); pv=np.ones(m); run=0.0
    while len(alive)>1:
        a=alive; k=len(a)
        dij=mu[a][:,None]-mu[a][None,:]
        bij=boot[:,a][:,:,None]-boot[:,a][:,None,:]
        dev=bij-dij[None]
        if stat=="T_R":
            vh=(dev**2).mean(0)
            t=np.zeros((k,k)); ok=vh>1e-14; t[ok]=dij[ok]/np.sqrt(vh[ok])
            Ts=np.zeros(len(boot))
            for b in range(len(boot)):
                tb=np.zeros((k,k)); tb[ok]=np.abs(dev[b][ok])/np.sqrt(vh[ok]); Ts[b]=tb.max()
            T=np.abs(t).max(); e=int(np.argmax(t.max(1)))
        else:
            di=dij.sum(1)/k; dib=bij.sum(2)/k; dv=dib-di
            vh=(dv**2).mean(0); sd=np.sqrt(vh)
            t=di/sd; Ts=(dv/sd).max(1); T=t.max(); e=int(np.argmax(t))
        p=float((Ts>T).mean()); run=max(run,p)
        if p>=alpha: break
        pv[a[e]]=run; alive.pop(e)
    for i in alive: pv[i]=1.0 if len(alive)==1 else run
    return alive,pv

def pw_ref(x, kind="stationary"):
    x=np.asarray(x,float); n=len(x)
    KN=max(5,int(math.ceil(math.sqrt(math.log10(n)))))
    mmax=int(math.ceil(math.sqrt(n)))+KN
    xc=x-x.mean(); R=np.array([xc[:n-k]@xc[k:]/n for k in range(mmax+1)]); rho=R/R[0]
    band=2*math.sqrt(math.log10(n)/n)
    mhat=None
    for m in range(0,mmax-KN+1):
        if np.all(np.abs(rho[m+1:m+KN+1])<band): mhat=m; break
    if mhat is None: mhat=mmax
    mhat=max(mhat,1)
    M=min(2*mhat,mmax)
    G=0.0; g0=R[0]
    for k in range(1,M+1):
        r=k/M; lam=1.0 if r<=0.5 else 2*(1-r)
        G+=2*lam*k*R[k]; g0+=2*lam*R[k]
    D=2*g0**2 if kind=="stationary" else 4/3*g0**2
    if D<=0: return 1.0
    b=(2*G**2/D)**(1/3)*n**(1/3)
    return float(min(max(b,1.0),min(3*math.sqrt(n),n/3)))

# ---------------------------------------------------------------- planted selection pipelines
def _corr_sel(Z,y,k=2): 
    c=np.abs((Z*(y-y.mean())[:,None]).mean(0)); return sorted(np.argsort(-c)[:k].tolist())
def v_global_scaler(X,y,n):            # leak: whole-sample scaler, selection on train
    Z=(X-X.mean(0))/X.std(0); return {"selected":_corr_sel(Z[:n],y[:n]),"settings":{"mu":X.mean(0)}}
def v_full_selection(X,y,n):           # leak: select on whole sample
    return {"selected":_corr_sel((X-X.mean(0))/X.std(0),y),"settings":{}}
def v_tune_on_test(X,y,n):
    best=min((0.01,0.1,1,10,100),key=lambda l:np.mean((y[n:]-X[n:]@np.linalg.solve(X[:n].T@X[:n]+l*np.eye(X.shape[1]),X[:n].T@y[:n]))**2)); return {"selected":[],"settings":{"lam":best}}
def v_coarse_tune_on_test(X,y,n):      # 2-point grid: leak often selects same value
    best=min((0.1,1e6),key=lambda l:np.mean((y[n:]-X[n:]@np.linalg.solve(X[:n].T@X[:n]+l*np.eye(X.shape[1]),X[:n].T@y[:n]))**2)); return {"selected":[],"settings":{"lam":best}}
def v_sign_leak(X,y,n):                # EVASION: sign-agreement over all rows (perm- and positive-scale-invariant)
    s=np.abs((np.sign(X)*np.sign(y)[:,None]).mean(0)); return {"selected":sorted(np.argsort(-s)[:2].tolist()),"settings":{}}
def v_rownorm_leak(X,y,n):             # EVASION: row-normalised features x sign(y), whole sample
    Z=X/np.linalg.norm(X,axis=1,keepdims=True); s=np.abs((Z*np.sign(y)[:,None]).mean(0)); return {"selected":sorted(np.argsort(-s)[:2].tolist()),"settings":{}}
def v_overlap_labels(X,y,n):           # clean wrt rows >= n (labels already carry overlap): out of scope
    return {"selected":_corr_sel(((X-X[:n].mean(0))/X[:n].std(0))[:n],y[:n]),"settings":{}}
def v_lookahead_cv(X,y,n):             # CV inside train with shuffled folds (look-ahead within train): not leakage wrt n_train
    idx=np.random.default_rng(0).permutation(n); best=None;be=9e9
    for l in (0.1,1,10):
        e=0
        for f in range(5):
            te=idx[f::5]; tr=np.setdiff1d(idx,te); b=np.linalg.solve(X[tr].T@X[tr]+l*np.eye(X.shape[1]),X[tr].T@y[tr]); e+=np.mean((y[te]-X[te]@b)**2)
        if e<be: be,best=e,l
    return {"selected":[],"settings":{"lam":best}}
def c_clean_scaler(X,y,n):
    mu,sd=X[:n].mean(0),X[:n].std(0); return {"selected":_corr_sel(((X-mu)/sd)[:n],y[:n]),"settings":{"mu":mu}}
def c_clean_ridge_path(X,y,n):
    best=min((0.1,1,10),key=lambda l:np.mean((y[n//2:n]-X[n//2:n]@np.linalg.solve(X[:n//2].T@X[:n//2]+l*np.eye(X.shape[1]),X[:n//2].T@y[:n//2]))**2)); return {"selected":[],"settings":{"lam":best}}
def c_clean_length(X,y,n):             # uses len(X) (invariant) legitimately
    k=max(1,len(X)//100); return {"selected":_corr_sel(X[:n],y[:n],k),"settings":{}}
LEAKS={"global_scaler":v_global_scaler,"full_selection":v_full_selection,"tune_on_test":v_tune_on_test,"coarse_tune_on_test":v_coarse_tune_on_test,"sign_leak(evasion)":v_sign_leak,"rownorm_leak(evasion)":v_rownorm_leak,"overlap_labels(out of scope)":v_overlap_labels,"lookahead_cv_in_train(not a leak wrt n_train)":v_lookahead_cv}
CLEAN={"clean_scaler":c_clean_scaler,"clean_ridge_path":c_clean_ridge_path,"clean_length":c_clean_length}

def v_sign_leak_sens(X, y, n):
    """Evasion: whole-sample sign-agreement selection (invariant to the scramble) plus a legitimate training-only setting so the sensitivity control is satisfied."""
    r = v_sign_leak(X, y, n)
    r["settings"] = {"mu": X[:n].mean(0)}
    return r
