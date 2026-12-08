#!/usr/bin/env python3
"""Reproduce the notebook's California Housing MLP HPO with an effective-space ablation."""

from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings
from typing import Callable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import optuna
from joblib import parallel_backend
from optuna.samplers import TPESampler
from sklearn.datasets import fetch_california_housing
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import ahco_rust


RAW_DIMENSION = 100
EFFECTIVE_DIMENSION = 9


def expand_effective_params(params: np.ndarray) -> np.ndarray:
    if params.shape != (EFFECTIVE_DIMENSION,):
        raise ValueError(f"expected {EFFECTIVE_DIMENSION} parameters, got {params.shape}")
    expanded = np.empty(RAW_DIMENSION, dtype=np.float64)
    expanded[:5] = params[:5]
    expanded[5] = params[5]
    expanded[6:50] = params[6]
    expanded[50] = params[7]
    expanded[51:] = params[8]
    return expanded


def compress_raw_params(params: np.ndarray) -> np.ndarray:
    if params.shape != (RAW_DIMENSION,):
        raise ValueError(f"expected {RAW_DIMENSION} parameters, got {params.shape}")
    return np.array(
        [
            *params[:5],
            params[5],
            np.mean(params[6:50]),
            params[50],
            np.mean(params[51:]),
        ],
        dtype=np.float64,
    )


def build_objective(cv_jobs: int = 1) -> tuple[Callable[[np.ndarray], float], str]:
    dataset = fetch_california_housing()
    features = StandardScaler().fit_transform(dataset.data[:400])
    target = dataset.target[:400]
    dataset_hash = hashlib.sha256(
        dataset.data[:400].tobytes() + target.tobytes()
    ).hexdigest()

    def objective(params: np.ndarray) -> float:
        hidden_layers = tuple(int(10 + value * 150) for value in params[:5])
        alpha = 10 ** (params[5] * 4 - 2) * (1.0 + np.mean(params[6:50]))
        learning_rate = 10 ** (params[50] * 3 - 4) * (1.0 + np.mean(params[51:]))
        model = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            alpha=float(alpha),
            learning_rate_init=float(learning_rate),
            max_iter=100,
            random_state=42,
        )
        if cv_jobs == 1:
            scores = cross_val_score(
                model,
                features,
                target,
                cv=3,
                scoring="neg_mean_absolute_error",
                n_jobs=1,
            )
        else:
            with parallel_backend("threading", n_jobs=cv_jobs):
                scores = cross_val_score(
                    model,
                    features,
                    target,
                    cv=3,
                    scoring="neg_mean_absolute_error",
                    n_jobs=cv_jobs,
                )
        return float(np.mean(scores))

    return objective, dataset_hash


def run_method(
    method: str,
    objective: Callable[[np.ndarray], float],
    dimension: int,
    budget: int,
    seed: int,
) -> tuple[float, list[dict], float]:
    evaluations: list[dict] = []
    started = time.perf_counter()

    def evaluate(point: np.ndarray) -> float:
        point = np.asarray(point, dtype=np.float64)
        objective_point = (
            expand_effective_params(point) if dimension == EFFECTIVE_DIMENSION else point
        )
        evaluation_started = time.perf_counter()
        score = objective(objective_point)
        elapsed = time.perf_counter() - evaluation_started
        if not np.isfinite(score):
            raise ValueError(f"{method} returned a non-finite score")
        evaluations.append(
            {
                "evaluation": len(evaluations) + 1,
                "score": score,
                "seconds": elapsed,
                "hidden_layers": json.dumps(
                    [int(10 + value * 150) for value in objective_point[:5]]
                ),
            }
        )
        return score

    if method == "AHCO":
        result = ahco_rust.run_ahco3(
            evaluate,
            dimension,
            budget,
            seed,
            kmax=min(14, dimension),
        )
        if int(result["evaluations"]) != budget:
            raise RuntimeError(f"AHCO used {result['evaluations']} calls, expected {budget}")
        best = float(result["best_score"])
    elif method == "Optuna-TPE":
        sampler = TPESampler(seed=seed, n_startup_trials=min(10, budget))
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def trial_objective(trial: optuna.Trial) -> float:
            point = np.array(
                [trial.suggest_float(f"x_{index}", 0.0, 1.0) for index in range(dimension)]
            )
            return evaluate(point)

        study.optimize(trial_objective, n_trials=budget, n_jobs=1)
        best = float(study.best_value)
    elif method == "Random":
        rng = np.random.RandomState(seed)
        best = -np.inf
        for _ in range(budget):
            best = max(best, evaluate(rng.uniform(0.0, 1.0, dimension)))
    else:
        raise ValueError(f"unknown method: {method}")

    if len(evaluations) != budget:
        raise RuntimeError(f"{method} used {len(evaluations)} calls, expected {budget}")
    return best, evaluations, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--cv-jobs",
        type=int,
        default=1,
        help="number of cross-validation folds to evaluate concurrently (threaded)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/california-mlp-100d-20eval-local"),
    )
    args = parser.parse_args()
    if args.budget < 2:
        parser.error("--budget must be at least 2")
    if args.cv_jobs < 1:
        parser.error("--cv-jobs must be at least 1")

    args.output.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []
    evaluation_rows: list[dict] = []
    objective, dataset_hash = build_objective(args.cv_jobs)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    configurations = [
        ("100D raw", RAW_DIMENSION, objective),
        ("9D effective", EFFECTIVE_DIMENSION, objective),
    ]
    methods = ["AHCO", "Optuna-TPE", "Random"]
    with threadpool_limits(limits=1):
        for representation, dimension, objective_fn in configurations:
            for seed in args.seeds:
                for method in methods:
                    best, evaluations, wall_seconds = run_method(
                        method, objective_fn, dimension, args.budget, seed
                    )
                    objective_seconds = sum(row["seconds"] for row in evaluations)
                    runs.append(
                        {
                            "representation": representation,
                            "dimension": dimension,
                            "method": method,
                            "seed": seed,
                            "budget": args.budget,
                            "cv_jobs": args.cv_jobs,
                            "best_neg_mae": best,
                            "wall_seconds": wall_seconds,
                            "objective_seconds": objective_seconds,
                            "optimizer_overhead_seconds": max(
                                0.0, wall_seconds - objective_seconds
                            ),
                        }
                    )
                    evaluation_rows.extend(
                        {
                            "representation": representation,
                            "dimension": dimension,
                            "method": method,
                            "seed": seed,
                            **row,
                        }
                        for row in evaluations
                    )
                    print(
                        f"{representation:14} {method:12} seed={seed:3} "
                        f"best={best:.6f} wall={wall_seconds:.2f}s "
                        f"objective={objective_seconds:.2f}s",
                        flush=True,
                    )

    def write_csv(filename: str, rows: list[dict]) -> None:
        path = args.output / filename
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("runs.csv", runs)
    write_csv("evaluations.csv", evaluation_rows)
    metadata = {
        "objective": (
            "Notebook California Housing MLP: first 400 rows, standardized features, "
            "5 hidden layers, max_iter=100, random_state=42, 3-fold negative MAE"
        ),
        "raw_dimension": RAW_DIMENSION,
        "effective_dimension": EFFECTIVE_DIMENSION,
        "budget": args.budget,
        "seeds": args.seeds,
        "dataset_sha256": dataset_hash,
        "ahco_rust": version("ahco-rust"),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "optimizer_source_sha256": hashlib.sha256(
            Path("ahco.rs").read_bytes()
        ).hexdigest(),
        "note": (
            "The 100 coordinates affect only 9 independent controls. Effective-space "
            "results are an exact reparameterization of the same objective. CV folds "
            "use the threaded joblib backend when cv_jobs is greater than 1."
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
