import sys,json,numpy as np
sys.path.insert(0,'.')
from src.validation.inference_report import panel_interval
def dgp(rng,G,T,kind,unb):
    ent=np.repeat(np.arange(G),T);per=np.tile(np.arange(T),G)
    mu=1.0
    if kind=='iid': x=mu+rng.normal(size=G*T)
    elif kind=='entity_effect': x=mu+rng.normal(size=G)[ent]+rng.normal(size=G*T)
    elif kind=='ar1_within':
        e=rng.normal(size=(G,T+50));y=np.zeros_like(e)
        for t in range(1,T+50): y[:,t]=0.7*y[:,t-1]+e[:,t]
        x=mu+y[:,50:].reshape(-1)
    elif kind=='cross_section':   x=mu+rng.normal(size=T)[per]+0.5*rng.normal(size=G*T)
    elif kind=='both': x=mu+rng.normal(size=G)[ent]+rng.normal(size=T)[per]+rng.normal(size=G*T)
    if unb:
        k=rng.random(G*T)>0.35
        # keep >=3 obs per entity/period
        for g in range(G): k[ent==g][:0]
        ent,per,x=ent[k],per[k],x[k]
    return x,ent,per
def run(G,T,kind,unb,R,seed0):
    cov={c:0 for c in('entity','time','two_way','none')};zero={c:0 for c in cov};ok=0
    for i in range(R):
        rng=np.random.default_rng(seed0+i)
        x,e,p=dgp(rng,G,T,kind,unb)
        if len(np.unique(e))<5 or len(np.unique(p))<5: continue
        ok+=1
        for c in cov:
            try:
                r=panel_interval(x,e,p,c)
            except Exception as ex: continue
            cov[c]+= r['lower']<=1.0<=r['upper']
            zero[c]+= r['se']==0
    return {c:round(cov[c]/ok,3) for c in cov},zero
for G,T,kind,unb in [(30,30,'both',False),(30,30,'ar1_within',False),(30,30,'cross_section',False),(10,40,'entity_effect',False),(6,40,'entity_effect',False),(5,40,'entity_effect',False),(30,30,'both',True),(10,30,'ar1_within',True),(6,40,'ar1_within',False),(40,6,'cross_section',False),(40,5,'cross_section',False)]:
    c,z=run(G,T,kind,unb,1500,5550000+G*1000)
    print(G,T,kind,unb,c,'zero_se',z,flush=True)
