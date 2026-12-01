"""Feature-level drift analysis built on ``stats`` and ``severity``.

``analyze_features`` takes reference and production frames (already typed: numerical
features as float, categorical features as text with NaN for missing) and returns one
result per feature. Benjamini-Hochberg correction is applied across all tested features
of the run before severities are assigned.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.monitoring import DriftConfig
from app.services.monitoring import severity as sev
from app.services.monitoring import stats

_MAX_CHART_CATEGORIES = 20


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str  # "numerical" | "categorical"
    data_type: str


def _r(value: float | None, digits: int = 6) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def _missing_rate(series: pd.Series) -> float:
    return float(series.isna().mean()) if len(series) else 0.0


def _numeric_values(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _summary(values: np.ndarray) -> dict[str, float | None]:
    if not values.size:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None}
    return {
        "mean": _r(values.mean()),
        "std": _r(values.std(ddof=1)) if values.size > 1 else None,
        "median": _r(np.median(values)),
        "min": _r(values.min()),
        "max": _r(values.max()),
    }


def _histogram(ref: np.ndarray, prod: np.ndarray, bins: int) -> dict[str, Any]:
    """Equal-width histogram on a shared range (0.5-99.5 % quantiles of both samples;
    values outside it are counted in the first/last bin)."""
    combined = np.concatenate([ref, prod])
    low, high = np.quantile(combined, [0.005, 0.995])
    if high <= low:
        low, high = float(combined.min()), float(combined.max())
    if high <= low:
        high = low + 1.0
    edges = np.linspace(low, high, bins + 1)

    def counts(values: np.ndarray) -> list[float]:
        clipped = np.clip(values, low, high)
        hist, _ = np.histogram(clipped, bins=edges)
        return (hist / max(1, values.size)).round(6).tolist()

    return {"bin_edges": [float(e) for e in edges], "reference": counts(ref), "production": counts(prod),
            "clipped_to_range": True}  # fmt: skip


def _analyze_numeric(spec: FeatureSpec, ref: pd.Series, prod: pd.Series, config: DriftConfig) -> dict[str, Any]:
    ref_values, prod_values = _numeric_values(ref), _numeric_values(prod)
    result: dict[str, Any] = {"primary_test": "ks" if config.methods.ks else None}
    result["reference_stats"] = _summary(ref_values)
    result["production_stats"] = _summary(prod_values)
    if ref_values.size < config.min_sample_size or prod_values.size < config.min_sample_size:
        return result

    edges = stats.quantile_edges(ref_values, config.psi_bins)
    ref_counts = stats.bin_counts(ref_values, edges).astype(float)
    prod_counts = stats.bin_counts(prod_values, edges).astype(float)
    result["psi"] = _r(stats.psi(ref_counts, prod_counts))
    if config.methods.jensen_shannon:
        result["js_divergence"] = _r(stats.js_divergence(ref_counts, prod_counts))
    if config.methods.ks:
        ks = stats.ks_test(ref_values, prod_values)
        result.update(statistic=_r(ks.statistic), ks_statistic=_r(ks.statistic), p_value=ks.p_value,
                      test_valid=True)  # fmt: skip
    labels = (
        [f"≤ {edges[0]:.4g}"]
        + [f"{edges[i - 1]:.4g} – {edges[i]:.4g}" for i in range(1, edges.size)]
        + [f"> {edges[-1]:.4g}"]
        if edges.size
        else ["all values"]
    )
    result["psi_bins"] = {
        "labels": labels,
        "interior_edges": [float(e) for e in edges],
        "reference": (ref_counts / ref_counts.sum()).round(6).tolist(),
        "production": (prod_counts / prod_counts.sum()).round(6).tolist(),
        "contributions": stats.psi_contributions(ref_counts, prod_counts).round(6).tolist(),
    }
    result["histogram"] = _histogram(ref_values, prod_values, config.histogram_bins)
    mean_ref, sd_ref = result["reference_stats"]["mean"], result["reference_stats"]["std"]
    mean_prod, sd_prod = result["production_stats"]["mean"], result["production_stats"]["std"]
    if sd_ref:
        result["mean_shift_sd"] = _r((mean_prod - mean_ref) / sd_ref, 4)
        result["std_ratio"] = _r(sd_prod / sd_ref, 4) if sd_prod is not None else None
    return result


def _analyze_categorical(
    spec: FeatureSpec, ref: pd.Series, prod: pd.Series, config: DriftConfig
) -> dict[str, Any]:
    ref_values = ref.dropna().astype(str).to_numpy()
    prod_values = prod.dropna().astype(str).to_numpy()
    result: dict[str, Any] = {"primary_test": "chi_square" if config.methods.chi_square else None}
    if ref_values.size < config.min_sample_size or prod_values.size < config.min_sample_size:
        return result

    vocabulary, ref_counts, prod_counts, new, missing = stats.category_counts(
        ref_values, prod_values, config.max_categories
    )
    prod_total = prod_counts.sum()
    new_counts = pd.Series(prod_values).value_counts()
    result["new_categories"] = [
        {"value": c, "production_count": int(new_counts.get(c, 0)),
         "production_share": _r(new_counts.get(c, 0) / prod_values.size)}  # fmt: skip
        for c in new[:50]
    ]
    result["new_category_count"] = len(new)
    result["new_category_share"] = _r(sum(new_counts.get(c, 0) for c in new) / prod_values.size)
    result["missing_categories"] = missing[:50]
    result["missing_category_count"] = len(missing)
    result["psi"] = _r(stats.psi(ref_counts, prod_counts))
    if config.methods.jensen_shannon:
        result["js_divergence"] = _r(stats.js_divergence(ref_counts, prod_counts))
    if config.methods.chi_square:
        chi = stats.chi_square_test(ref_counts, prod_counts)
        result.update(statistic=_r(chi.statistic), chi_square_statistic=_r(chi.statistic),
                      p_value=chi.p_value, test_valid=chi.valid, test_note=chi.note,
                      cramers_v=_r(chi.effect_size), degrees_of_freedom=chi.degrees_of_freedom)  # fmt: skip
    ref_total = ref_counts.sum()
    order = sorted(range(len(vocabulary)), key=lambda i: -(ref_counts[i] + prod_counts[i]))[:_MAX_CHART_CATEGORIES]
    contributions = stats.psi_contributions(ref_counts, prod_counts)
    result["categories"] = {
        "values": [vocabulary[i] for i in order],
        "reference": [_r(ref_counts[i] / ref_total) for i in order],
        "production": [_r(prod_counts[i] / prod_total) for i in order],
        "contributions": [_r(contributions[i]) for i in order],
        "is_new": [vocabulary[i] in new for i in order],
        "total_categories": len(vocabulary),
    }
    return result


def _explain(result: dict[str, Any], config: DriftConfig) -> str:
    name = result["name"]
    status = result["status"]
    if status == "insufficient_data":
        return (
            f"Only {result['reference_size']:,} reference and {result['production_size']:,} production "
            f"values; at least {config.min_sample_size} of each are needed for a reliable comparison."
        )
    psi_value = result.get("psi")
    test = result.get("primary_test")
    q = result.get("adjusted_p_value")
    parts = [f"PSI {psi_value:.3f}"]
    if result.get("js_divergence") is not None:
        parts.append(f"JS divergence {result['js_divergence']:.3f}")
    if test == "ks" and result.get("p_value") is not None:
        parts.append(f"KS D = {result['ks_statistic']:.3f}, adjusted p = {q:.3g}")
    elif test == "chi_square" and result.get("p_value") is not None:
        validity = "" if result.get("test_valid") else " (unreliable)"
        parts.append(f"chi-square adjusted p = {q:.3g}{validity}, Cramér's V = {result.get('cramers_v') or 0:.3f}")
    evidence = "; ".join(parts)
    messages = {
        "no_drift": f"No meaningful change in {name} ({evidence}).",
        "significant_negligible": (
            f"{name} differs statistically but the effect is negligible ({evidence}); with large "
            "samples tiny differences become significant."
        ),
        "not_significant": (
            f"{name} shows an effect estimate above the PSI threshold that is not statistically "
            f"significant at this sample size ({evidence}); it may be sampling noise."
        ),
        "drift": f"{name} has shifted with {result['severity']} severity ({evidence}).",
        "drift_unconfirmed": (
            f"{name} shows a {result['severity']} PSI-level change but no valid significance test "
            f"supports it ({evidence})."
        ),
    }
    text = messages[status]
    if result.get("new_category_count"):
        share = result.get("new_category_share") or 0
        text += f" {result['new_category_count']} new categor{'y' if result['new_category_count'] == 1 else 'ies'} ({share:.1%} of production values)."
    if result.get("missing_rate_flag"):
        text += f" Missing values changed by {result['missing_rate_change'] * 100:+.1f} percentage points."
    if result.get("mean_shift_sd") is not None and status in ("drift", "drift_unconfirmed"):
        text += f" Mean moved {result['mean_shift_sd']:+.2f} reference SDs; SD ratio {result.get('std_ratio')}."
    return text


def analyze_features(
    specs: list[FeatureSpec], reference: pd.DataFrame, production: pd.DataFrame, config: DriftConfig
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for spec in specs:
        ref, prod = reference[spec.name], production[spec.name]
        if spec.kind == "numerical":
            ref_n, prod_n = _numeric_values(ref).size, _numeric_values(prod).size
        else:
            ref_n, prod_n = int(ref.notna().sum()), int(prod.notna().sum())
        ref_missing, prod_missing = _missing_rate(ref), _missing_rate(prod)
        base: dict[str, Any] = {
            "name": spec.name,
            "kind": spec.kind,
            "data_type": spec.data_type,
            "reference_size": ref_n,
            "production_size": prod_n,
            "reference_missing_rate": _r(ref_missing),
            "production_missing_rate": _r(prod_missing),
            "missing_rate_change": _r(prod_missing - ref_missing),
            "missing_rate_flag": abs(prod_missing - ref_missing) >= config.missing_rate_threshold,
            "statistic": None, "p_value": None, "adjusted_p_value": None, "test_valid": None,
            "psi": None, "js_divergence": None, "ks_statistic": None, "cramers_v": None,
        }  # fmt: skip
        detail = (
            _analyze_numeric(spec, ref, prod, config)
            if spec.kind == "numerical"
            else _analyze_categorical(spec, ref, prod, config)
        )
        results.append({**base, **detail})

    # Multiple-testing correction across every valid test in this run.
    tested = [r["p_value"] if r.get("test_valid") else None for r in results]
    adjusted = stats.benjamini_hochberg(tested) if config.multiple_testing == "benjamini_hochberg" else tested
    for result, q in zip(results, adjusted, strict=True):
        result["adjusted_p_value"] = q
        thresholds = config.thresholds_for(result["name"])
        result["thresholds"] = thresholds.model_dump()
        result["significance_level"] = config.significance_level
        result["multiple_testing"] = config.multiple_testing
        if result.get("psi") is None:
            result.update(status="insufficient_data", severity=None, significant=None, practical_drift=False)
        else:
            significant = None if q is None else bool(q < config.significance_level)
            band = sev.psi_band(result["psi"], thresholds)
            severity, status = sev.classify(band, significant)
            result.update(significant=significant, psi_band=band, severity=severity, status=status,
                          practical_drift=sev.rank(severity) >= sev.rank("low"))  # fmt: skip
        js = result.get("js_divergence")
        result["js_threshold"] = config.js_threshold
        result["js_flag"] = js is not None and js >= config.js_threshold
        result["new_category_flag"] = (result.get("new_category_share") or 0) >= config.new_category_share_threshold and bool(
            result.get("new_category_count")
        )
        result["explanation"] = _explain(result, config)
    return results


def summary_row(result: dict[str, Any]) -> dict[str, Any]:
    """The compact per-feature row used in tables (no distributions)."""
    keys = (
        "name", "kind", "data_type", "reference_size", "production_size", "primary_test",
        "statistic", "p_value", "adjusted_p_value", "test_valid", "psi", "js_divergence",
        "ks_statistic", "cramers_v", "js_flag", "significant", "severity", "status", "practical_drift",
        "missing_rate_change", "missing_rate_flag", "new_category_count", "new_category_flag",
    )  # fmt: skip
    return {key: result.get(key) for key in keys}
