"""References behind the library. ``status`` says what was checked: bibliographic details were verified by web search on 2026-12-02 (title, authors, venue, year, volume and pages as listed in the status string);
**no result of any paper is claimed to be replicated**: every method is implemented from the paper's formulas and tested against analytical benchmarks."""

from __future__ import annotations

V = "bibliographic details verified by web search 2026-12-02; implemented from the formulas, not replicated"

REFERENCES: dict[str, dict] = {
    "ksg2004": {"citation": "Kraskov, A., Stögbauer, H., Grassberger, P. Estimating mutual information. Physical Review E 69, 066138 (2004); erratum Phys. Rev. E 83, 019903 (2011)", "status": V},
    "schreiber2000": {"citation": "Schreiber, T. Measuring information transfer. Physical Review Letters 85(2), 461-464 (2000); arXiv:nlin/0001042", "status": V},
    "frenzel2007": {"citation": "Frenzel, S., Pompe, B. Partial mutual information for coupling analysis of multivariate time series. Physical Review Letters 99, 204101 (2007)", "status": V + " (the estimator's details beyond the abstract were not read)"},
    "massey1990": {"citation": "Massey, J. L. Causality, feedback and directed information. Proc. International Symposium on Information Theory and its Applications (ISITA), Waikiki, Hawaii, Nov. 1990", "status": "conference, authorship and year verified by web search 2026-12-02 via secondary sources; page numbers and full text not seen"},
    "marschinski2002": {"citation": "Marschinski, R., Kantz, H. Analysing the information flow between financial time series: an improved estimator for transfer entropy. European Physical Journal B 30(2), 275-281 (2002), doi:10.1140/epjb/e2002-00379-2", "status": V},
    "peng2005": {"citation": "Peng, H., Long, F., Ding, C. Feature selection based on mutual information: criteria of max-dependency, max-relevance, and min-redundancy. IEEE Trans. Pattern Analysis and Machine Intelligence 27(8), 1226-1238 (2005)", "status": V},
    "fleuret2004": {"citation": "Fleuret, F. Fast binary feature selection with conditional mutual information. Journal of Machine Learning Research 5, 1531-1555 (2004)", "status": V},
    "szekely2007": {"citation": "Székely, G. J., Rizzo, M. L., Bakirov, N. K. Measuring and testing dependence by correlation of distances. Annals of Statistics 35(6), 2769-2794 (2007), doi:10.1214/009053607000000505", "status": V},
    "szekely2014": {"citation": "Székely, G. J., Rizzo, M. L. Partial distance correlation with methods for dissimilarities. Annals of Statistics 42(6), 2382-2412 (2014), doi:10.1214/14-AOS1255 (the U-centred, unbiased estimator)", "status": V},
    "gretton2005": {"citation": "Gretton, A., Bousquet, O., Smola, A., Schölkopf, B. Measuring statistical dependence with Hilbert-Schmidt norms. ALT 2005, LNCS 3734, 63-77, doi:10.1007/11564089_7", "status": V},
    "song2012": {"citation": "Song, L., Smola, A., Gretton, A., Bedo, J., Borgwardt, K. Feature selection via dependence maximization. Journal of Machine Learning Research 13, 1393-1434 (2012)", "status": V + " (that the U-statistic form used here is the one in this paper is the author's reading, not re-derived from the text)"},
}
