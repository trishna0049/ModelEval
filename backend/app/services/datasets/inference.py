"""Schema inference on top of column profiles.

Produces column kinds/types, identifier candidates, ranked *suggestions* for the target
column and a recommended feature set. Nothing here selects a target: suggestions are
shown to the user, who confirms or changes them explicitly.
"""

import re

from app.schemas.dataset import ColumnProfile, ColumnSchema, SchemaInference, TargetSuggestion

# Common names for supervised-learning targets (compared case-insensitively).
_TARGET_NAMES = frozenset(
    {
        "target", "label", "labels", "class", "y", "outcome", "response", "output",
        "result", "churn", "churned", "default", "fraud", "is_fraud", "isfraud",
        "survived", "diagnosis", "defaulted", "converted", "clicked", "purchased",
    }
)  # fmt: skip
_TARGET_NAME_PARTS = ("target", "label", "class")
_ID_NAMES = frozenset(
    {
        "id", "uuid", "guid", "index", "idx", "key", "pk", "rowid", "row_id",
        "row_number", "rownum", "record_id", "recordid",
    }
)  # fmt: skip
_ID_SUFFIX = re.compile(r"(?:^|[_\-\s.])(id|uuid|guid|key)$")
_CAMEL_ID_SUFFIX = re.compile(r"[a-z0-9](Id|ID)$")
_MIN_ROWS_FOR_UNIQUENESS_RULE = 20
_MAX_TARGET_LEVELS = 20
_MAX_SUGGESTIONS = 5


def _tokens(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [token for token in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if token]


def looks_like_identifier_name(name: str) -> bool:
    stripped = name.strip()
    lowered = stripped.lower()
    return (
        lowered in _ID_NAMES
        or lowered.startswith("unnamed")
        or bool(_ID_SUFFIX.search(lowered))
        or bool(_CAMEL_ID_SUFFIX.search(stripped))
    )


def _identifier_reason(column: ColumnProfile) -> str | None:
    if column.kind == "empty" or column.data_type in ("float", "boolean") or column.count < 2:
        return None
    unique_ratio = column.unique_count / column.count
    if (
        column.unique_count == column.count
        and column.missing_count == 0
        and column.count >= _MIN_ROWS_FOR_UNIQUENESS_RULE
    ):
        return f"Every one of the {column.count:,} values is unique."
    if looks_like_identifier_name(column.name) and unique_ratio >= 0.9:
        return f"Name looks like an identifier and {unique_ratio:.0%} of values are unique."
    return None


def _target_suggestion(
    column: ColumnProfile, position: int, total_columns: int
) -> TargetSuggestion | None:
    if column.kind == "empty" or column.unique_count <= 1:
        return None
    score = 0
    reasons: list[str] = []
    lowered = column.name.strip().lower()
    tokens = _tokens(column.name)

    if lowered in _TARGET_NAMES:
        score += 3
        reasons.append(f"'{column.name}' is a common name for a target column.")
    elif any(part in tokens for part in _TARGET_NAME_PARTS) or lowered.startswith(("is_", "has_")):
        score += 2
        reasons.append(f"The name '{column.name}' suggests a label.")

    if column.kind == "categorical" and column.unique_count == 2:
        score += 2
        reasons.append("Binary column (2 distinct values), typical of a classification label.")
    elif column.kind == "categorical" and column.unique_count <= _MAX_TARGET_LEVELS:
        score += 1
        reasons.append(f"Low-cardinality column ({column.unique_count} distinct values).")
    elif column.kind == "numerical" and score == 0:
        # Continuous columns are only suggested (as regression targets) by name.
        return None

    if position == total_columns - 1 and score > 0:
        score += 1
        reasons.append("Last column in the file, a common place for the target.")
    if column.missing_count == 0 and score > 0:
        reasons.append("No missing values.")

    if score < 2:
        return None
    confidence = "high" if score >= 5 else "medium" if score >= 3 else "low"
    return TargetSuggestion(column=column.name, confidence=confidence, score=score, reasons=reasons)


def infer_schema(profiles: list[ColumnProfile]) -> SchemaInference:
    columns: list[ColumnSchema] = []
    for position, profile in enumerate(profiles):
        reason = _identifier_reason(profile)
        columns.append(
            ColumnSchema(
                name=profile.name,
                position=position,
                kind=profile.kind,
                data_type=profile.data_type,
                non_missing_count=profile.count,
                missing_count=profile.missing_count,
                missing_pct=profile.missing_pct,
                unique_count=profile.unique_count,
                unique_count_exact=profile.unique_count_exact,
                is_constant=profile.kind != "empty" and profile.unique_count == 1,
                is_identifier_candidate=reason is not None,
                identifier_reason=reason,
                kind_reason=profile.kind_reason,
            )
        )

    identifiers = [column.name for column in columns if column.is_identifier_candidate]
    suggestions = [
        suggestion
        for position, profile in enumerate(profiles)
        if profile.name not in identifiers
        and (suggestion := _target_suggestion(profile, position, len(profiles))) is not None
    ]
    suggestions.sort(key=lambda s: (-s.score, s.column))

    recommended = [
        column.name
        for column in columns
        if not column.is_identifier_candidate and column.kind != "empty" and not column.is_constant
    ]
    return SchemaInference(
        columns=columns,
        target_suggestions=suggestions[:_MAX_SUGGESTIONS],
        identifier_columns=identifiers,
        recommended_feature_columns=recommended,
    )
