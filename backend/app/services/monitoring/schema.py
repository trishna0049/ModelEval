"""Schema compatibility between a model, its reference data and production data.

Columns are matched by exact name. Types are compared by family: numeric (integer,
float) versus text (string, boolean). A model feature that is absent from either
dataset, or whose type family differs, makes the comparison *incompatible*; the run is
refused unless the user explicitly opts into analysing only the compatible features.
"""

from app.schemas.dataset import ColumnSchema, SchemaInference
from app.schemas.monitoring import DriftConfig, SchemaColumnReport, SchemaReport

NUMERIC = frozenset({"integer", "float"})


def _family(column: ColumnSchema | None) -> str | None:
    if column is None:
        return None
    if column.kind == "empty":
        return "empty"
    return "numeric" if column.data_type in NUMERIC else "text"


def _describe(column: ColumnSchema | None) -> str | None:
    return None if column is None else f"{column.kind} · {column.data_type}"


def validate_schema(
    *,
    model_features: list[str],
    target_column: str,
    reference: SchemaInference,
    production: SchemaInference,
    reference_rows: int,
    production_rows: int,
    config: DriftConfig,
) -> SchemaReport:
    ref_cols = {c.name: c for c in reference.columns}
    prod_cols = {c.name: c for c in production.columns}
    identifiers = set(reference.identifier_columns)
    columns: list[SchemaColumnReport] = []
    issues: list[str] = []
    warnings: list[str] = []
    analyse: list[str] = []
    excluded: list[str] = []
    missing: list[str] = []
    mismatched: list[str] = []
    predictions_possible = True

    def missing_rates(name: str) -> dict[str, float | None]:
        ref, prod = ref_cols.get(name), prod_cols.get(name)
        return {
            "reference_missing_rate": None if ref is None else round(ref.missing_pct / 100, 6),
            "production_missing_rate": None if prod is None else round(prod.missing_pct / 100, 6),
        }

    candidates = list(model_features)
    if config.include_target and target_column not in candidates:
        candidates.append(target_column)

    for name in candidates:
        role = "target" if name == target_column else "feature"
        ref, prod = ref_cols.get(name), prod_cols.get(name)
        entry = {"name": name, "role": role, "reference_type": _describe(ref),
                 "production_type": _describe(prod), **missing_rates(name)}  # fmt: skip
        if ref is None or prod is None:
            where = "reference" if ref is None else "production"
            status = "missing_in_reference" if ref is None else "missing_in_production"
            columns.append(SchemaColumnReport(**entry, status=status,
                                              message=f"Column is missing from the {where} dataset."))  # fmt: skip
            missing.append(name)
            issues.append(f"'{name}' is missing from the {where} dataset.")
            if role == "feature" and prod is None:
                predictions_possible = False
            continue
        ref_family, prod_family = _family(ref), _family(prod)
        if "empty" in (ref_family, prod_family):
            where = "reference" if ref_family == "empty" else "production"
            columns.append(SchemaColumnReport(**entry, status="warning",
                                              message=f"Every value is missing in the {where} data."))  # fmt: skip
            warnings.append(f"'{name}' has no values in the {where} data; it cannot be compared.")
            analyse.append(name)
            continue
        if ref_family != prod_family:
            columns.append(SchemaColumnReport(**entry, status="type_mismatch",
                                              message=f"Type differs: {ref_family} in reference, {prod_family} in production."))  # fmt: skip
            mismatched.append(name)
            issues.append(f"'{name}' is {ref_family} in the reference data but {prod_family} in production.")
            if role == "feature":
                predictions_possible = False
            continue
        if role == "feature" and name in identifiers and not config.include_identifiers:
            columns.append(SchemaColumnReport(**{**entry, "role": "identifier"}, status="excluded",
                                              message="Looks like an identifier; excluded from drift analysis."))  # fmt: skip
            excluded.append(name)
            continue
        message = None
        status = "compatible"
        if ref.kind != prod.kind:
            status = "warning"
            message = f"Inferred as {ref.kind} in reference and {prod.kind} in production; analysed as {ref.kind}."
            warnings.append(f"'{name}': {message}")
        ref_rate, prod_rate = ref.missing_pct / 100, prod.missing_pct / 100
        if abs(prod_rate - ref_rate) >= config.missing_rate_threshold:
            status = "warning"
            message = ((message + " ") if message else "") + (
                f"Missing values {ref_rate:.1%} -> {prod_rate:.1%}."
            )
            warnings.append(f"'{name}': missing values changed from {ref_rate:.1%} to {prod_rate:.1%}.")
        columns.append(SchemaColumnReport(**entry, status=status, message=message))
        analyse.append(name)

    labels_available = target_column in prod_cols and prod_cols[target_column].kind != "empty"
    if target_column in prod_cols and not config.include_target:
        columns.append(SchemaColumnReport(name=target_column, role="target",
                                          reference_type=_describe(ref_cols.get(target_column)),
                                          production_type=_describe(prod_cols[target_column]),
                                          status="excluded", **missing_rates(target_column),
                                          message="Target: used for performance monitoring, not feature drift."))  # fmt: skip

    order_column = config.sequential.order_column if config.sequential.enabled else None
    if order_column:
        if order_column not in prod_cols:
            issues.append(f"The sequential order column '{order_column}' is missing from production.")
        elif order_column not in candidates:
            columns.append(SchemaColumnReport(name=order_column, role="order", reference_type=_describe(ref_cols.get(order_column)),
                                              production_type=_describe(prod_cols[order_column]), status="compatible",
                                              message="Orders production rows for sequential detection."))  # fmt: skip

    known = set(candidates) | {target_column} | ({order_column} if order_column else set())
    extra = [name for name in prod_cols if name not in known]
    for name in extra:
        columns.append(SchemaColumnReport(name=name, role="extra", reference_type=_describe(ref_cols.get(name)),
                                          production_type=_describe(prod_cols[name]), status="extra",
                                          message="Not a model input; ignored."))  # fmt: skip
    for label, rows in (("reference", reference_rows), ("production", production_rows)):
        if rows < config.min_sample_size:
            warnings.append(
                f"The {label} dataset has {rows} rows, fewer than the minimum sample size of "
                f"{config.min_sample_size}; features will be reported as insufficient data."
            )
    if not analyse:
        issues.append("No feature can be compared between the two datasets.")

    status = "incompatible" if issues else "compatible_with_warnings" if warnings else "compatible"
    return SchemaReport(
        status=status,
        columns=columns,
        features_to_analyse=analyse,
        excluded_features=excluded,
        missing_features=missing,
        extra_columns=extra,
        type_mismatches=mismatched,
        labels_available=labels_available,
        predictions_possible=predictions_possible,
        reference_rows=reference_rows,
        production_rows=production_rows,
        issues=issues,
        warnings=warnings,
    )
