"""Train several classifiers, calibrate their probabilities, and compare.

Run:  python main.py            (writes figures + results.csv to ./outputs)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from calibration_utils import (plot_metric_bars, plot_probability_histograms,
                               plot_reliability_diagrams, score_probabilities)

SEED = 42
OUT = Path("outputs")
CALIBRATORS = {"Platt (sigmoid)": "sigmoid", "Isotonic": "isotonic"}
FN_COST, FP_COST = 5.0, 1.0  # a missed positive is 5x worse than a false alarm


def load_data():
    """Imbalanced (~20% positive), noisy, non-linear binary problem (churn-like)."""
    X, y = make_classification(
        n_samples=30_000, n_features=20, n_informative=8, n_redundant=4,
        n_clusters_per_class=4, weights=[0.8, 0.2], flip_y=0.03, class_sep=0.9,
        random_state=SEED)
    # 50% train (fit model) / 20% calibration (fit calibrator) / 30% test (evaluate only)
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, train_size=0.5, stratify=y, random_state=SEED)
    X_cal, X_te, y_cal, y_te = train_test_split(X_rest, y_rest, train_size=0.4, stratify=y_rest,
                                                random_state=SEED)
    return (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te)


def build_models():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                            random_state=SEED),
        "Naive Bayes": GaussianNB(),
    }


def expected_cost(y_true, y_prob, threshold):
    """Total misclassification cost when flagging every case with prob >= threshold."""
    flagged = y_prob >= threshold
    return FN_COST * np.sum(~flagged & (y_true == 1)) + FP_COST * np.sum(flagged & (y_true == 0))


def main():
    OUT.mkdir(exist_ok=True)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = load_data()
    print(f"train {len(y_tr)}, calibration {len(y_cal)}, test {len(y_te)}; "
          f"positive rate {y_te.mean():.1%}")

    probs, rows = {}, []
    for name, model in build_models().items():
        model.fit(X_tr, y_tr)
        probs[(name, "Uncalibrated")] = model.predict_proba(X_te)[:, 1]
        for label, method in CALIBRATORS.items():
            calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
            calibrated.fit(X_cal, y_cal)  # learns only the probability mapping
            probs[(name, label)] = calibrated.predict_proba(X_te)[:, 1]

    models = list(dict.fromkeys(m for m, _ in probs))
    methods = ["Uncalibrated", *CALIBRATORS]
    for (model, method), p in probs.items():
        rows.append({"Model": model, "Method": method, **score_probabilities(y_te, p)})
    results = pd.DataFrame(rows)

    # Decision analysis: the cost-optimal threshold is FP/(FP+FN) ONLY if probabilities are calibrated.
    threshold = FP_COST / (FP_COST + FN_COST)
    results["Cost@t*"] = [expected_cost(y_te, probs[(r.Model, r.Method)], threshold)
                          for r in results.itertuples()]
    results.to_csv(OUT / "results.csv", index=False)
    print(f"\nDecision threshold t* = {threshold:.3f} (FN cost {FN_COST}, FP cost {FP_COST})\n")
    print(results.round(4).to_string(index=False))

    plot_reliability_diagrams(y_te, probs, models, methods, OUT / "reliability_diagrams.png")
    plot_probability_histograms(probs, models, methods, OUT / "probability_histograms.png")
    plot_metric_bars(results, OUT / "metric_comparison.png")
    print(f"\nFigures and results.csv saved to {OUT.resolve()}")


if __name__ == "__main__":
    main()
