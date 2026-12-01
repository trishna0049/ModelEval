"""Severity classification: the documented rules behind every drift label.

Feature-level rules (applied in order)

1. Sample size. If either sample has fewer than ``min_sample_size`` non-missing values
   the status is ``insufficient_data`` and no severity is assigned: the estimates are
   too unstable to support a finding.
2. Practical effect. The PSI value is mapped to a band using the (possibly per-feature)
   thresholds: below ``low`` -> none; ``[low, moderate)`` -> low; ``[moderate, high)`` ->
   moderate; ``[high, critical)`` -> high; ``>= critical`` -> critical.
3. Statistical evidence. The feature's test (KS for numerical, chi-square for
   categorical) is significant when its p-value, after Benjamini-Hochberg correction
   across all features in the run (unless disabled), is below ``significance_level``.
   A chi-square test whose expected-count assumptions fail, or a disabled test, gives
   *no* statistical evidence either way.
4. Combination. Severity is never derived from a p-value alone:

   ===============================  ==========================  =========================
   PSI band                         test result                 severity / status
   ===============================  ==========================  =========================
   none                             significant                 none / significant_negligible
   none                             not significant / no test   none / no_drift
   low and above                    significant                 band / drift
   low and above                    not significant             none / not_significant
   low and above                    no valid test               min(band, moderate) /
                                                                drift_unconfirmed
   ===============================  ==========================  =========================

   ``significant_negligible`` is statistical but not practical significance (common
   with very large samples). ``not_significant`` means a large effect estimate that is
   compatible with sampling noise at this sample size.

Overall data-drift rules

* ``insufficient_data`` when no feature could be analysed.
* overall severity = the highest feature severity.
* status ``drift`` when the share of analysed features with severity >= low reaches
  ``overall_drift_share`` or any feature is high/critical; ``minor_drift`` when some
  features drift below that; otherwise ``no_drift``.
"""

from app.schemas.monitoring import SEVERITY_ORDER, PsiThresholds


def psi_band(value: float, thresholds: PsiThresholds) -> str:
    if value >= thresholds.critical:
        return "critical"
    if value >= thresholds.high:
        return "high"
    if value >= thresholds.moderate:
        return "moderate"
    if value >= thresholds.low:
        return "low"
    return "none"


def rank(severity: str | None) -> int:
    return SEVERITY_ORDER.index(severity) if severity in SEVERITY_ORDER else -1


def classify(band: str, significant: bool | None) -> tuple[str, str]:
    """(severity, status) from the PSI band and the statistical evidence."""
    if band == "none":
        return "none", "significant_negligible" if significant else "no_drift"
    if significant is True:
        return band, "drift"
    if significant is False:
        return "none", "not_significant"
    capped = band if rank(band) <= rank("moderate") else "moderate"
    return capped, "drift_unconfirmed"


def overall(severities: list[str | None], drift_share_threshold: float) -> dict:
    analysed = [s for s in severities if s is not None]
    if not analysed:
        return {"status": "insufficient_data", "severity": None, "analysed": 0, "drifted": 0,
                "drift_share": None}  # fmt: skip
    drifted = [s for s in analysed if rank(s) >= rank("low")]
    share = len(drifted) / len(analysed)
    highest = max(analysed, key=rank)
    if share >= drift_share_threshold or rank(highest) >= rank("high"):
        status = "drift"
    elif drifted:
        status = "minor_drift"
    else:
        status = "no_drift"
    return {"status": status, "severity": highest, "analysed": len(analysed),
            "drifted": len(drifted), "drift_share": round(share, 4)}  # fmt: skip
