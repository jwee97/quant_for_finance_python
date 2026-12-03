"""Dynamic residual network statistical arbitrage (MASTER_SPEC section 7).

Modules (each states its assumptions and formulas):

* ``factors``       rolling, point-in-time factor residualisation (time-series, cross-sectional, PCA) with shrinkage
* ``graphs``        residual correlation / partial-correlation networks, graphical lasso with stability selection, FDR control, time-varying graphical lasso (temporal fusion)
* ``leadlag``       lead-lag networks (lagged cross-correlation, Granger F-tests, Hayashi-Yoshida contrast for asynchronous data)
* ``cointegration`` Engle-Granger / Johansen pair networks on cumulative residuals
* ``signals``       graph-Laplacian smoothing, neighbour-implied residuals, Ornstein-Uhlenbeck scores, centrality and contagion factors
* ``topology``      edge persistence, Jaccard, spectral stability, bootstrap
* ``orthogonal``    network-alpha orthogonalisation and incremental-alpha tests
* ``pit``           the point-in-time audit: rewrite the future, require unchanged output
* ``sim``           simulations with a known planted truth
* ``compare``       the benchmark harness (linear factor, PCA residual, conventional pairs, non-graph ML)
* ``gnn``           small, tested graph neural layers (GCN, GAT, temporal, dynamic embeddings)
* ``similarity``    sector / industry / fundamental-similarity networks from data held by the platform

Everything is a research tool: nothing here is evidence of alpha. Simulations are labelled synthetic.
"""
