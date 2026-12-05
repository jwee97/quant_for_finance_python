"""Participation and volume limits, partial fills at the level of an order schedule (S19.0.03, S19.0.10, S19.0.11).

A parent order of ``Q`` units is worked in intervals with market volumes ``v_k``. Two limits can bind, and they are different things:

* a **participation constraint** (``rate``): in each interval our trades may be at most a fraction ``rate`` of the volume traded in it. ``share = "total"`` defines the fraction of the TOTAL volume
  including ours (our units ``<= rate / (1 - rate)`` times the others'), the usual meaning of "participate at 10%"; ``share = "others"`` limits us to ``rate`` times the others' volume;
* a **volume limit** (``max_adv_share``): our total in the session may be at most that fraction of the average daily volume, a number that must be KNOWN BEFORE the order (``adv`` is the prior
  average; a limit built from the realised day volume peeks at the future).

Quantities are rounded DOWN to whole lots, so a limit is never exceeded by rounding. The unfilled remainder is reported, never assumed done: an order that cannot complete within the intervals is a partial
fill (and the shortfall decomposition of ``attribution.py`` charges the unfilled part as opportunity cost).

Information: with ``basis = "concurrent"`` the cap of interval ``k`` uses ``v_k`` (a follow-the-tape algorithm that trades a fraction of the volume as it prints); it never uses ``v_{k+1}``; ``basis = "prior"`` uses
the volume of the previous interval only. ``tests/test_execution_sim_costs.py`` rewrites the future and requires the earlier children to be unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PovResult:
    children: np.ndarray
    cumulative: np.ndarray
    unfilled: float
    completed_at: int | None
    binding: list                     # per interval: "rate", "volume_limit", "remaining" or "none"
    caps: np.ndarray


def _floor_lots(x: float, lot: float) -> float:
    lots = x / lot
    return math.floor(lots + max(1e-9, 4.0 * np.finfo(float).eps * lots)) * lot


def pov_schedule(quantity: float, volumes, rate: float, lot: float = 1.0, share: str = "total", max_adv_share: float | None = None, adv: float | None = None, basis: str = "concurrent") -> PovResult:
    """Work ``quantity`` units through intervals with volumes ``volumes`` at a participation ``rate`` (and an optional session volume limit ``max_adv_share`` of ``adv``). See the module docstring."""
    v = np.asarray(volumes, dtype=float)
    if quantity <= 0 or not np.all(np.isfinite(v)) or np.any(v < 0) or not (0 < rate <= 1) or lot <= 0 or share not in ("total", "others") or basis not in ("concurrent", "prior"):
        raise ValueError("quantity > 0, finite non-negative volumes, 0 < rate <= 1, lot > 0, share total/others, basis concurrent/prior")
    if share == "total" and rate >= 1:
        raise ValueError("a share of the total volume must be below 1")
    if (max_adv_share is None) != (adv is None) or (max_adv_share is not None and not (0 < max_adv_share <= 1 and adv > 0)):
        raise ValueError("max_adv_share in (0, 1] needs a positive adv, and neither without the other")
    mult = rate / (1.0 - rate) if share == "total" else rate
    n = len(v)
    basis_v = v if basis == "concurrent" else np.r_[0.0, v[:-1]]
    caps = np.array([_floor_lots(mult * x, lot) for x in basis_v])
    session = _floor_lots(max_adv_share * adv, lot) if max_adv_share is not None else math.inf
    children, binding = np.zeros(n), []
    done, remaining = 0.0, float(quantity)
    completed = None
    for k in range(n):
        bounds = {"remaining": remaining, "rate": float(caps[k]), "volume_limit": session - done}
        label = min(bounds, key=lambda name: bounds[name])                                       # the binding limit (ties go to the order's own remainder first)
        take = _floor_lots(max(bounds[label], 0.0), lot)
        take = min(take, _floor_lots(remaining, lot)) if remaining >= lot else 0.0
        children[k] = take
        done += take
        remaining -= take
        binding.append(label if take > 0 or label != "remaining" else "none")
        if remaining < lot * (1 - 1e-9) and completed is None:
            completed = k
    return PovResult(children, np.cumsum(children), float(max(remaining, 0.0)), completed, binding, caps)
