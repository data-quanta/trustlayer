"""Split-conformal quantiles."""
from __future__ import annotations

import numpy as np


def conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample (1 - alpha) quantile; inf if there are too few scores for that level."""
    s = np.sort(np.asarray(scores, float))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float(s[k - 1]) if 0 < k <= len(s) else float("inf")


def group_quantiles(scores, groups, alpha: float) -> dict:
    """One conformal quantile per group label (Mondrian conformal)."""
    scores, groups = np.asarray(scores, float), np.asarray(groups)
    return {g: conformal_quantile(scores[groups == g], alpha) for g in np.unique(groups)}
