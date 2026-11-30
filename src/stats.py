"""Paired comparison statistics.

The unit of analysis is one IMAGE (an independent seed), never a pixel: pixels inside one
image share the same noise realization and reconstruction, so they are not independent.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def paired_summary(new: np.ndarray, old: np.ndarray, confidence: float = 0.95) -> dict:
    """Summarize per-image differences d_i = new_i - old_i.

    Returns mean, standard deviation, a t-based confidence interval for the mean
    difference (n - 1 degrees of freedom), the median, the number of images where new > old,
    and the two-sided Wilcoxon signed-rank p-value (no normality assumption).
    """
    new = np.asarray(new, dtype=float)
    old = np.asarray(old, dtype=float)
    d = new - old
    n = d.size
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    try:
        p_wilcoxon = float(stats.wilcoxon(d).pvalue) if n > 1 and np.any(d != 0) else 1.0
    except ValueError:
        p_wilcoxon = float("nan")
    return {
        "n": n,
        "mean_diff": mean,
        "sd_diff": sd,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "median_diff": float(np.median(d)),
        "wins": int(np.sum(d > 0)),
        "p_wilcoxon": p_wilcoxon,
    }
