import sys,numpy as np,json
sys.path.insert(0,'.')
import statsmodels.api as sm
from scipy import stats
from src.validation import inference_adapter as ia
def run(n,rho,R,seed0):
    c={'iid':0,'hac_adapter':0,'hac_sm':0,'stat_boot':0}
    for i in range(R):
        rng=np.random.default_rng(seed0+i)
        e=rng.normal(size=n+100); x=np.zeros(n+100)
        for t in range(1,n+100): x[t]=rho*x[t-1]+e[t]
        x=x[100:]
        se=x.std(ddof=1)/np.sqrt(n); c['iid']+=abs(x.mean())<=stats.t.ppf(.975,n-1)*se
        h=ia.series_interval(x,'mean','hac'); c['hac_adapter']+=h['lower']<=0<=h['upper']
        L=int(4*(n/100)**(2/9)); f=sm.OLS(x,np.ones(n)).fit(cov_type='HAC',cov_kwds={'maxlags':L})
        lo,hi=f.conf_int()[0]; c['hac_sm']+=lo<=0<=hi
        s=ia.series_interval(x,'mean','stationary',n_boot=399,seed=int(rng.integers(0,2**31-1))); c['stat_boot']+=s['lower']<=0<=s['upper']
    return {k:v/R for k,v in c.items()}
for n in (250,1000):
    for rho in (0.0,0.5):
        print(n,rho,run(n,rho,1200,4_400_000+n+int(rho*10)*100000),flush=True)
