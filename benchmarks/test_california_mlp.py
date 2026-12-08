import warnings
from types import SimpleNamespace

import numpy as np
from sklearn.exceptions import ConvergenceWarning

import benchmarks.run_california_mlp as california_mlp
from benchmarks.run_california_mlp import (
    EFFECTIVE_DIMENSION,
    RAW_DIMENSION,
    compress_raw_params,
    expand_effective_params,
)


def test_effective_parameterization_preserves_raw_objective_controls():
    raw = np.random.default_rng(42).random(RAW_DIMENSION)
    effective = compress_raw_params(raw)
    expanded = expand_effective_params(effective)

    assert effective.shape == (EFFECTIVE_DIMENSION,)
    np.testing.assert_array_equal(expanded[:6], raw[:6])
    np.testing.assert_allclose(expanded[6:50], np.mean(raw[6:50]))
    assert expanded[50] == raw[50]
    np.testing.assert_allclose(expanded[51:], np.mean(raw[51:]))


def test_threaded_cv_preserves_objective_score(monkeypatch):
    rng = np.random.default_rng(42)
    dataset = SimpleNamespace(
        data=rng.normal(size=(48, 6)),
        target=rng.normal(size=48),
    )
    monkeypatch.setattr(california_mlp, "fetch_california_housing", lambda: dataset)
    params = np.full(RAW_DIMENSION, 0.2)

    sequential_objective, _ = california_mlp.build_objective(cv_jobs=1)
    threaded_objective, _ = california_mlp.build_objective(cv_jobs=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sequential_score = sequential_objective(params)
        threaded_score = threaded_objective(params)

    assert sequential_score == threaded_score
