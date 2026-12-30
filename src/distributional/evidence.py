"""Sequential evidence that one distributional forecaster beats another (reuses ``validation.sequential``).

Two forecasters are compared on the same targets by the per-forecast score difference ``D_t = score_A - score_B`` (CRPS, log score or any proper score; lower is better). The anytime-valid comparison of
``validation.sequential.compare_forecasters`` needs ``|D_t| <= bound`` with ``bound`` declared BEFORE the data; a score such as the CRPS of a return is not bounded in principle, so:

* with a declared ``bound`` differences outside ``[-bound, bound]`` are CLIPPED and counted, and the claim is then about the clipped difference (reported); the e-process, its confidence sequence for the mean
  difference and the verdict are anytime-valid for that clipped quantity under the engine's assumptions (conditionally constant mean difference, see ``docs/sequential_evidence.md``);
* without one, the largest observed ``|D|`` is used and the result is marked NOT anytime-valid (the engine says so).

A fixed-sample Diebold-Mariano test with a Newey-West variance (``lag = horizon - 1`` for overlapping horizons) is returned beside it for the usual (peeking-sensitive) reading. Scores of overlapping
horizons are dependent; the e-process assumes each difference has conditional mean zero under the null given the past, which overlapping multi-step forecasts violate unless thinned to one per horizon
(``stride``): the result reports the thinning.
"""

from __future__ import annotations

import numpy as np

from ..validation import sequential as sq
from . import scoring as sc


def compare_scores(score_a, score_b, bound: float | None = None, alpha: float = 0.05, stride: int = 1, lag: int = 0, grid: int = 201) -> dict:
    a, b = sc.as_vector(score_a, "score_a", min_len=20), sc.as_vector(score_b, "score_b", min_len=20)
    if len(a) != len(b):
        raise ValueError("the two score series must have the same length")
    if not (isinstance(stride, int) and 1 <= stride <= 250) or not 0.0 < alpha < 0.5 or not (isinstance(grid, int) and 51 <= grid <= 801):
        raise ValueError("stride 1..250, alpha in (0, 0.5), grid 51..801")
    score_a, score_b = a, b
    a, b = a[::stride], b[::stride]
    d = a - b
    clipped = 0
    if bound is not None:
        if not (np.isfinite(bound) and bound > 0):
            raise ValueError("bound must be positive")
        clipped = int((np.abs(d) > bound).sum())
        d = np.clip(d, -bound, bound)
        a, b = d, np.zeros_like(d)
    elif np.all(d == 0):
        raise ValueError("the two forecasters have identical scores: nothing to compare")
    r = sq.compare_forecasters(a, b, bound=bound, alpha=alpha, grid=grid)
    dm = sc.skill_test(score_a[::stride], score_b[::stride], lag=lag)                                             # the UNclipped differences
    from ..validation import inference_report as ir

    inference = {"diebold_mariano": ir.inference_stamp("diebold_mariano", lag=int(lag), assumptions="Newey-West variance of the score difference; stride-thinned"),
                 "sequential": ir.inference_stamp("e_process", assumptions="bounded differences: anytime-valid confidence sequence (betting e-process)")}
    ir.build_report("distributional.compare_scores", [{"name": "diebold_mariano", "estimate": float(dm["mean_difference"]), "inference": inference["diebold_mariano"]},
                                                      {"name": "sequential", "estimate": float(r["mean_loss_difference"]), "inference": inference["sequential"]}])
    return {"inference": inference, "n": r["n"], "stride": stride, "bound": r["bound"], "bound_declared": bound is not None, "anytime_valid": r["anytime_valid"], "clipped_differences": clipped, "mean_score_difference": r["mean_loss_difference"],
            "verdict": r["verdict"], "a_better_first_index": r["a_better_first_index"], "b_better_first_index": r["b_better_first_index"], "log_e_a_better": r["log_e_a_better"], "log_e_b_better": r["log_e_b_better"],
            "confidence_sequence": r["confidence_sequence"].to_dict(),
            "diebold_mariano": dm, "notes": r["notes"] + ([f"{clipped} differences were clipped to the declared bound: the claim is about the clipped difference"] if clipped else []),
            "reading": "negative mean difference: A has the lower (better) score"}
