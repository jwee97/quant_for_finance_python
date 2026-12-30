import sys,json,numpy as np
sys.path.insert(0,'.')
from multiprocessing import Pool
from src.validation.model_confidence_set import model_confidence_set as mcs
def gen(dgp,rng,n,m):
    if dgp=='chi2': return rng.standard_normal((n,m))**2
    if dgp=='normal': return rng.standard_normal((n,m))+5
    if dgp=='lognorm': return np.exp(0.7*rng.standard_normal((n,m)))
    if dgp=='t5sq': return rng.standard_t(5,(n,m))**2
    if dgp=='expo': return rng.exponential(1,(n,m))
    if dgp=='common': # common factor
        f=rng.standard_normal((n,1)); return (0.8*f+0.6*rng.standard_normal((n,m)))**2
    if dgp=='ar1sq':
        e=rng.standard_normal((n+100,m)); x=np.zeros_like(e)
        for t in range(1,n+100): x[t]=0.5*x[t-1]+e[t]
        return x[100:]**2
    if dgp=='identical':
        c=rng.standard_normal((n,1))**2; return np.repeat(c,m,axis=1)
def one(a):
    dgp,n,m,stat,seed,rule=a
    rng=np.random.default_rng(seed)
    L=gen(dgp,rng,n,m)
    r=mcs(L,0.10,stat,999,seed=int(rng.integers(0,2**31-1)),block_rule=rule)
    return len(r['members'])==m
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/2/n)/d; h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return c-h,c+h
if __name__=='__main__':
    dgp,n,m,R,rule=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
    base=int(sys.argv[6])
    out={}
    with Pool(4) as p:
        for stat in ('T_R','T_max'):
            res=p.map(one,[(dgp,n,m,stat,base+i,rule) for i in range(R)],chunksize=20)
            k=sum(res); lo,hi=wilson(k,R)
            out[stat]=(k/R,lo,hi,float(np.sqrt(k/R*(1-k/R)/R)))
    print(json.dumps({'dgp':dgp,'n':n,'m':m,'R':R,'rule':rule,**out}),flush=True)
