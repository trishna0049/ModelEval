"""Statistical primitives for drift detection.

All functions are pure (numpy/scipy in, numbers out) so they can be exercised directly by
the controlled drift experiments.

Binning (numerical PSI and Jensen-Shannon)
    Bin edges are the reference quantiles at ``1/k, 2/k, ... (k-1)/k`` (default k = 10,
    deciles). Duplicate edges (ties, discrete values) are merged, so heavily tied
    features get fewer bins. The outermost bins are open-ended (-inf, +inf), so every
    production value, including values outside the reference range, lands in a bin.
    Reference and production are always histogrammed on the *same* edges.

Categorical vocabulary
    The union of reference and production categories. Categories seen only in
    production get a reference count of zero and are reported as new. When the union
    exceeds ``max_categories``, the least frequent (by combined count) are pooled into
    ``__other__`` so sparse tails cannot dominate the statistics.

PSI
    ``PSI = sum((p_i - q_i) * ln(p_i / q_i))`` with p = production and q = reference
    proportions. Zero counts are handled with additive (Laplace) smoothing of 0.5 per
    bin before normalising, so PSI stays finite for empty or new bins.
    Conventional reading: < 0.10 negligible, 0.10-0.25 moderate, > 0.25 major shift.

Jensen-Shannon divergence
    Base-2 divergence in [0, 1] between the (unsmoothed) proportion vectors on the shared
    bins / vocabulary. It is symmetric and finite even with empty bins.

KS test
    Two-sample Kolmogorov-Smirnov (scipy, automatic exact/asymptotic p-value). The
    statistic D (max CDF gap, in [0, 1]) is itself an effect size.

Chi-square test of homogeneity
    2 x K contingency table (reference vs production counts). Categories with expected
    count < 5 are pooled before testing; if Cochran's rule (no expected count < 1 and at
    most 20 % below 5) still fails, the p-value is reported as unreliable and is not used
    for significance. Cramer's V is reported as the effect size because with large
    samples tiny, unimportant differences become "significant".
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats
from scipy.spatial.distance import jensenshannon

PSI_SMOOTHING = 0.5
OTHER = "__other__"
MIN_EXPECTED = 5.0


# ---------------------------------------------------------------------------
# Binning and frequencies
# ---------------------------------------------------------------------------


def quantile_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Interior bin edges from reference quantiles (ties merged)."""
    if reference.size == 0:
        return np.array([])
    # Inverted-CDF quantiles are actual data values, so discrete/tied features get edges
    # at observed values instead of interpolated points between them.
    quantiles = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1], method="inverted_cdf")
    return np.unique(quantiles)


def bin_counts(values: np.ndarray, interior_edges: np.ndarray) -> np.ndarray:
    """Counts in the open-ended bins defined by the interior edges.

    Bin i holds values in (edge[i-1], edge[i]] so a tied edge value always falls in the
    same bin for both samples.
    """
    index = np.searchsorted(interior_edges, values, side="left")
    return np.bincount(index, minlength=interior_edges.size + 1)


def category_counts(
    reference: Sequence[str], production: Sequence[str], max_categories: int
) -> tuple[list[str], np.ndarray, np.ndarray, list[str], list[str]]:
    """Aligned counts over a shared vocabulary.

    Returns (vocabulary, reference counts, production counts, new categories,
    categories missing from production). Pools the rarest categories into ``__other__``
    when the vocabulary is larger than ``max_categories``.
    """
    ref_values, ref_counts = np.unique(np.asarray(reference, dtype=object).astype(str), return_counts=True)
    prod_values, prod_counts = np.unique(np.asarray(production, dtype=object).astype(str), return_counts=True)
    ref_map = dict(zip(ref_values.tolist(), ref_counts.tolist(), strict=True))
    prod_map = dict(zip(prod_values.tolist(), prod_counts.tolist(), strict=True))
    new = sorted(set(prod_map) - set(ref_map), key=lambda c: -prod_map[c])
    missing = sorted(set(ref_map) - set(prod_map), key=lambda c: -ref_map[c])

    vocabulary = sorted(set(ref_map) | set(prod_map), key=lambda c: -(ref_map.get(c, 0) + prod_map.get(c, 0)))
    if len(vocabulary) > max_categories:
        kept, pooled = vocabulary[: max_categories - 1], vocabulary[max_categories - 1 :]
        ref = [ref_map.get(c, 0) for c in kept] + [sum(ref_map.get(c, 0) for c in pooled)]
        prod = [prod_map.get(c, 0) for c in kept] + [sum(prod_map.get(c, 0) for c in pooled)]
        vocabulary = [*kept, OTHER]
    else:
        ref = [ref_map.get(c, 0) for c in vocabulary]
        prod = [prod_map.get(c, 0) for c in vocabulary]
    return vocabulary, np.asarray(ref, dtype=float), np.asarray(prod, dtype=float), new, missing


# ---------------------------------------------------------------------------
# Divergences
# ---------------------------------------------------------------------------


def psi(reference_counts: np.ndarray, production_counts: np.ndarray) -> float:
    q = (reference_counts + PSI_SMOOTHING) / (reference_counts.sum() + PSI_SMOOTHING * reference_counts.size)
    p = (production_counts + PSI_SMOOTHING) / (production_counts.sum() + PSI_SMOOTHING * production_counts.size)
    return float(np.sum((p - q) * np.log(p / q)))


def psi_contributions(reference_counts: np.ndarray, production_counts: np.ndarray) -> np.ndarray:
    q = (reference_counts + PSI_SMOOTHING) / (reference_counts.sum() + PSI_SMOOTHING * reference_counts.size)
    p = (production_counts + PSI_SMOOTHING) / (production_counts.sum() + PSI_SMOOTHING * production_counts.size)
    return (p - q) * np.log(p / q)


def js_divergence(reference_counts: np.ndarray, production_counts: np.ndarray) -> float:
    if reference_counts.sum() == 0 or production_counts.sum() == 0:
        return float("nan")
    distance = jensenshannon(reference_counts, production_counts, base=2)
    return float(distance**2)


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TestResult:
    statistic: float
    p_value: float | None
    valid: bool
    note: str | None = None
    effect_size: float | None = None
    degrees_of_freedom: int | None = None


def ks_test(reference: np.ndarray, production: np.ndarray) -> TestResult:
    result = scipy_stats.ks_2samp(reference, production, alternative="two-sided", method="auto")
    statistic = float(result.statistic)
    return TestResult(statistic=statistic, p_value=float(result.pvalue), valid=True, effect_size=statistic)


def chi_square_test(reference_counts: np.ndarray, production_counts: np.ndarray) -> TestResult:
    """Chi-square homogeneity test with pooling of low-expected categories."""
    table = np.vstack([reference_counts, production_counts]).astype(float)
    table = table[:, table.sum(axis=0) > 0]

    def expected(t: np.ndarray) -> np.ndarray:
        return np.outer(t.sum(axis=1), t.sum(axis=0)) / t.sum()

    # Merge the smallest category into the next smallest until every expected count is at
    # least 5 (or only two categories remain).
    pooled = 0
    while table.shape[1] > 2 and expected(table).min() < MIN_EXPECTED:
        order = np.argsort(table.sum(axis=0))
        smallest, next_smallest = order[0], order[1]
        table[:, next_smallest] += table[:, smallest]
        table = np.delete(table, smallest, axis=1)
        pooled += 1
    if table.shape[1] < 2:
        return TestResult(statistic=0.0, p_value=None, valid=False,
                          note="Fewer than two categories remain; no test possible.")  # fmt: skip
    exp = expected(table)
    statistic, p_value, dof, _ = scipy_stats.chi2_contingency(table, correction=False)
    n = table.sum()
    cramers_v = float(np.sqrt(statistic / (n * (min(table.shape) - 1)))) if n else None
    cochran_ok = exp.min() >= 1 and (exp < MIN_EXPECTED).mean() <= 0.2
    note = f"{pooled} sparse categor{'y' if pooled == 1 else 'ies'} pooled (expected count < 5)." if pooled else None
    if not cochran_ok:
        note = ((note + " ") if note else "") + (
            "Expected counts are too small for the chi-square approximation (Cochran's rule); "
            "the p-value is not reliable."
        )
    return TestResult(
        statistic=float(statistic),
        p_value=float(p_value),
        valid=bool(cochran_ok),
        note=note,
        effect_size=cramers_v,
        degrees_of_freedom=int(dof),
    )


def benjamini_hochberg(p_values: Sequence[float | None]) -> list[float | None]:
    """BH-adjusted p-values (q-values); ``None`` entries are skipped and stay ``None``."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    adjusted: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if not m:
        return adjusted
    order = sorted(indexed, key=lambda item: item[1])
    running = 1.0
    for rank in range(m, 0, -1):
        index, p = order[rank - 1]
        running = min(running, p * m / rank)
        # BH values are never below the raw p-value; clamp away floating-point error.
        adjusted[index] = min(1.0, max(p, running))
    return adjusted
