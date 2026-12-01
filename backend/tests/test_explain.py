"""SHAP explanations on actually trained pipelines (no database)."""

import numpy as np
import pytest

from app.services.diagnosis.explain import PipelineExplainer, global_importance, local_explanation, original_columns
from app.services.models.catalog import ALGORITHMS
from app.services.models.training import train_and_evaluate
from tests.test_model_training import classification_frame, make_config, regression_frame

FEATURES = ["x1", "x2", "city"]


def _explainer(algorithm: str, frame=None, **config_overrides):  # type: ignore[no-untyped-def]
    task = ALGORITHMS[algorithm].task_type
    frame = frame if frame is not None else (classification_frame() if task == "classification" else regression_frame())
    result = train_and_evaluate(frame, make_config(task, algorithm, numeric=["x1", "x2"], categorical=["city"], **config_overrides))
    explainer = PipelineExplainer(result.pipeline, task_type=task, label_classes=result.label_classes,
                                  positive_class=result.positive_class, background=frame[FEATURES].head(150),
                                  feature_columns=FEATURES)  # fmt: skip
    return frame, result, explainer


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_shap_values_add_up_to_the_model_output(algorithm: str) -> None:
    frame, result, explainer = _explainer(algorithm)
    X = frame[FEATURES].head(120)
    explanation = explainer.explain(X)
    assert explanation.values.shape == (120, 3) and explanation.feature_names == ["x1", "x2", "city"]
    reconstructed = explanation.base_values + explanation.values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, explainer.model_output(X, explanation), atol=1e-4)
    if ALGORITHMS[algorithm].task_type == "classification":
        assert explanation.explained_class == result.positive_class
    else:
        np.testing.assert_allclose(explainer.model_output(X, explanation), result.pipeline.predict(X), atol=1e-8)


def test_positive_class_at_index_zero_flips_the_sign() -> None:
    frame = classification_frame()
    _, _, default = _explainer("xgboost_classifier", frame, positive_class="yes")
    _, _, flipped = _explainer("xgboost_classifier", frame, positive_class="no")
    X = frame[FEATURES].head(50)
    a, b = default.explain(X), flipped.explain(X)
    assert (a.explained_class, b.explained_class) == ("yes", "no")
    np.testing.assert_allclose(a.values, -b.values, atol=1e-6)
    np.testing.assert_allclose(b.base_values + b.values.sum(axis=1), flipped.model_output(X, b), atol=1e-4)


def test_multiclass_explains_each_rows_predicted_class() -> None:
    frame = classification_frame(classes=3)
    _, result, explainer = _explainer("random_forest_classifier", frame)
    X = frame[FEATURES].head(60)
    explanation = explainer.explain(X)
    predicted = [result.label_classes[i] for i in result.pipeline.predict_proba(X).argmax(axis=1)]
    assert explanation.explained_classes == predicted
    np.testing.assert_allclose(explanation.base_values + explanation.values.sum(axis=1), explainer.model_output(X, explanation), atol=1e-6)


def test_linear_shap_matches_closed_form() -> None:
    frame, result, explainer = _explainer("linear_regression", hyperparameters={"fit_intercept": True})
    X = frame[FEATURES].head(40)
    explanation = explainer.explain(X)
    pre, model = result.pipeline.named_steps["preprocess"], result.pipeline.named_steps["model"]
    transformed = pre.transform(X)
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    background = pre.transform(frame[FEATURES].head(150))
    background = background.toarray() if hasattr(background, "toarray") else background
    expected = model.coef_ * (transformed - background.mean(axis=0))  # interventional linear SHAP
    x1_column = list(pre.get_feature_names_out()).index("num__x1")
    np.testing.assert_allclose(explanation.values[:, 0], expected[:, x1_column], atol=1e-8)


def test_one_hot_levels_are_summed_back_to_the_column() -> None:
    names = ["num__x1", "cat__city_oslo", "cat__city_rome", "cat__city_rome_north", "cat__city_infrequent_sklearn"]
    assert original_columns(names, ["city", "city_rome"]) == ["x1", "city", "city", "city_rome", "city"]


def test_global_importance_and_local_explanation() -> None:
    frame, _, explainer = _explainer("xgboost_classifier")
    X = frame[FEATURES].head(200)
    explanation = explainer.explain(X)
    importance = global_importance(explanation)
    assert importance[0]["feature"] == "x1" and sum(r["share"] for r in importance) == pytest.approx(1.0, abs=1e-5)
    outputs = explainer.model_output(X, explanation)
    local = local_explanation(explanation, 3, X, float(outputs[3]))
    assert local["additivity_error"] < 1e-4 and local["output_space"] == "log-odds"
    assert {c["feature"] for c in local["contributions"]} == {"x1", "x2", "city"}
