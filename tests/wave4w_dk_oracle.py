"""Batch exact-diffuse Gaussian oracle (mpmath): smoothed states and diffuse log-likelihood of a linear Gaussian state-space model with a diffuse initial state, computed
by joint conditioning on the observed values (no Kalman recursion, no statsmodels), the limit kappa -> infinity taken with a prior variance of 1e40 at 70 digits."""
import mpmath as mp

mp.mp.dps = 70


def exact_diffuse(y, T, Z, H, Q, kappa=None):
    with mp.workdps(70):                              # local precision: other tests change the global mp.dps
        return _exact_diffuse(y, T, Z, H, Q, mp.mpf(10) ** 40 if kappa is None else kappa)


def _exact_diffuse(y, T, Z, H, Q, kappa):
    n, k = len(y), len(T)
    Tm = mp.matrix(T)
    Zm = mp.matrix([Z])                                  # 1 x k
    Qm = mp.matrix(Q)
    P = mp.eye(k) * kappa                                # Var(alpha_0)
    Vs = []                                              # Var(alpha_t)
    cur = P
    Vs.append(cur)
    for t in range(1, n):
        cur = Tm * cur * Tm.T + Qm
        Vs.append(cur)
    obs = [t for t in range(n) if y[t] == y[t]]
    m = len(obs)
    Tp = [mp.eye(k)]
    for _ in range(n):
        Tp.append(Tp[-1] * Tm)

    def cov(s, t):                                       # Cov(alpha_s, alpha_t)
        if s <= t:
            return Vs[s] * Tp[t - s].T
        return Tp[s - t] * Vs[t]
    V = mp.matrix(m, m)
    for a, s in enumerate(obs):
        for b, t in enumerate(obs):
            c = (Zm * cov(s, t) * Zm.T)[0]
            V[a, b] = c + (H if a == b else 0)
    yv = mp.matrix([mp.mpf(float(y[t])) for t in obs])
    w = mp.lu_solve(V, yv)
    sm = []
    for t in range(n):
        acc = mp.zeros(k, 1)
        for b, s in enumerate(obs):
            acc += (cov(t, s) * Zm.T) * w[b]
        sm.append([float(acc[i]) for i in range(k)])
    # diffuse loglik: log p + (d/2) log kappa + (d/2) log 2pi, d = k
    logdet = mp.log(mp.det(V))
    q = (yv.T * w)[0]
    ll = -mp.mpf(m) / 2 * mp.log(2 * mp.pi) - logdet / 2 - q / 2 + mp.mpf(k) / 2 * mp.log(kappa) + mp.mpf(k) / 2 * mp.log(2 * mp.pi)
    return sm, float(ll)
