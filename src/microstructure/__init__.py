"""Market microstructure: order flow and liquidity estimators, a limit-order-book simulator, market making, and optimal execution.

    order_flow     trade classification, order-flow imbalance, Kyle lambda, Amihud, Roll, Corwin-Schultz, effective/realized spread, VPIN
    lob            a zero-intelligence Poisson limit order book (Cont-Stoikov-Talreja)
    market_making  Avellaneda-Stoikov quotes and a Monte Carlo market maker with inventory limits and adverse selection
    hawkes         Hawkes processes (exponential/power-law kernels, marks, states, factor-adjusted baselines): exact likelihood, MLE, penalised fits, stability
    hawkes_sim     Ogata thinning, cluster representation, Cox benchmarks, order-book event streams
    hawkes_diag    time-rescaling, parameter recovery, bootstrap, the spurious cross-excitation study
    hawkes_apps    forecasting, liquidity shocks, cancellation, networks, market making, execution timing, adapters
    execution      Almgren-Chriss optimal schedule, efficient frontier, TWAP/VWAP, implementation shortfall
"""

from . import execution, lob, market_making, order_flow
from . import hawkes, hawkes_apps, hawkes_diag, hawkes_sim
