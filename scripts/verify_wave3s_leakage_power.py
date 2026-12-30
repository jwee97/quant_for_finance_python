import sys,json,numpy as np
sys.path.insert(0,'.')
from src.validation.selection_leakage import selection_leakage_test as T
def topk(X,y,idx,k=2):
    Z=(X[idx]-X[idx].mean(0))/(X[idx].std(0)+1e-12); c=np.abs((Z*(y[idx]-y[idx].mean())[:,None]).mean(0)); return sorted(np.argsort(-c)[:k].tolist())
def ridge_cv(X,y,tr,grid=(0.01,0.1,1,10,100),va=None):
    A=X[tr];b=y[tr]
    def f(lam): 
        n=len(A);cut=int(.7*n); w=np.linalg.solve(A[:cut].T@A[:cut]+lam*np.eye(A.shape[1]),A[:cut].T@b[:cut]); return np.mean((b[cut:]-A[cut:]@w)**2)
    return min(grid,key=f)
# pipelines: (X,y,n_train)->dict
def clean_a(X,y,n): return {"selected":topk(X,y,np.arange(n)),"settings":{"mu":X[:n].mean(0),"sd":X[:n].std(0)}}
def clean_b(X,y,n): s=topk(X,y,np.arange(n)); return {"selected":s,"settings":{"lam":ridge_cv(X[:,s],y,np.arange(n))}}
def clean_c(X,y,n):
    # forward selection on training + internal seeded CV folds
    rng=np.random.default_rng(3); A,b=X[:n],y[:n]; sel=[]
    for _ in range(2):
        best=None
        for j in range(A.shape[1]):
            if j in sel: continue
            cols=sel+[j]; w=np.linalg.lstsq(A[:,cols],b,rcond=None)[0]; r=((b-A[:,cols]@w)**2).mean()
            if best is None or r<best[0]: best=(r,j)
        sel.append(best[1])
    perm=rng.permutation(n)[:n//2]
    return {"selected":sorted(sel),"settings":{"cvidx":perm[:3].tolist()}}
def leak_a(X,y,n): # select on full sample then CV on train
    s=topk(X,y,np.arange(len(X))); return {"selected":s,"settings":{"lam":ridge_cv(X[:,s],y,np.arange(n))}}
def leak_a_sel_only(X,y,n): return {"selected":topk(X,y,np.arange(len(X)))}
def leak_b(X,y,n): # target-derived selection using full y with train-only X stats
    Z=(X-X[:n].mean(0))/(X[:n].std(0)+1e-12); c=np.abs((Z*(y-y.mean())[:,None]).mean(0)); return {"selected":sorted(np.argsort(-c)[:2].tolist())}
def leak_c(X,y,n): # scaling on full data, selection on train after scaling; report only selected
    Z=(X-X.mean(0))/(X.std(0)+1e-12); return {"selected":topk(Z,y,np.arange(n))}
def leak_c_const(X,y,n): return {"selected":topk(X,y,np.arange(n)),"settings":{"mu":X.mean(0)}}
def leak_d(X,y,n): # tune on test: choose lam by test-fold error, report lam only
    A,b=X[:n],y[:n]; At,bt=X[n:],y[n:]
    def f(lam): w=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@b); return np.mean((bt-At@w)**2)
    return {"settings":{"lam":min((0.01,0.1,1,10,100),key=f)}}
def mk(rng,n,p,beta):
    X=rng.standard_normal((n,p)); y=X[:,:2]@np.array([beta,beta/2])+rng.standard_normal(n); return X,y

import collections
R=600
for name,fn in [('leak_a_sel_only',leak_a_sel_only),('leak_b',leak_b),('leak_d',leak_d)]:
    tab=collections.defaultdict(lambda: collections.Counter())
    for i in range(R):
        rng=np.random.default_rng(8800000+i)
        n=int(rng.choice([120,240,400])); p=int(rng.choice([4,8,20])); beta=float(rng.choice([0.0,0.3,1.0,3.0]))
        X,y=mk(rng,n,p,beta); nt=int(n*2/3)
        tab[beta][T(fn,X,y,nt,3,int(i))['status']]+=1
    print(name,{b:dict(c) for b,c in sorted(tab.items())})
# global standardisation affecting a ridge tune
def leak_c2(X,y,n):
    Z=(X-X.mean(0))/(X.std(0)+1e-12); s=topk(Z,y,np.arange(n)); return {"selected":s,"settings":{"lam":ridge_cv(Z[:,s],y,np.arange(n))}}
def clean_c2(X,y,n):
    Z=(X-X[:n].mean(0))/(X[:n].std(0)+1e-12); s=topk(Z,y,np.arange(n)); return {"selected":s,"settings":{"lam":ridge_cv(Z[:,s],y,np.arange(n))}}
for name,fn in [('leak_c2',leak_c2),('clean_c2',clean_c2)]:
    c=collections.Counter()
    for i in range(300):
        rng=np.random.default_rng(8900000+i); X,y=mk(rng,240,8,float(rng.choice([0.3,1.0,3.0]))); c[T(fn,X,y,160,3,i)['status']]+=1
    print(name,dict(c))
