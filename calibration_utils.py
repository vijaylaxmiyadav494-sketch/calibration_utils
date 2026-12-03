"""Calibration metrics and plotting helpers."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """ECE: bin-size-weighted mean |observed frequency - mean predicted probability|."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bin_ids = np.digitize(y_prob, np.linspace(0, 1, n_bins + 1)[1:-1])  # 0 .. n_bins-1
    ece = 0.0
    for b in range(n_bins):
        in_bin = bin_ids == b
        if in_bin.any():
            ece += in_bin.mean() * abs(y_true[in_bin].mean() - y_prob[in_bin].mean())
    return ece


def score_probabilities(y_true, y_prob):
    """All headline metrics for one set of predicted probabilities."""
    return {
        "AUC": roc_auc_score(y_true, y_prob),
        "Brier": brier_score_loss(y_true, y_prob),
        "LogLoss": log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6)),
        "ECE": expected_calibration_error(y_true, y_prob),
    }


def plot_reliability_diagrams(y_true, probs, models, methods, path, n_bins=10):
    """One panel per model; each panel overlays the raw and calibrated curves."""
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.6), sharey=True)
    for ax, model in zip(np.atleast_1d(axes), models):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
        for method in methods:
            frac_pos, mean_pred = calibration_curve(
                y_true, probs[(model, method)], n_bins=n_bins, strategy="quantile")
            ax.plot(mean_pred, frac_pos, marker="o", ms=4, lw=1.6, label=method)
        ax.set(title=model, xlabel="Mean predicted probability", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Observed fraction of positives")
    np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Reliability diagrams (test set, 10 quantile bins)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_probability_histograms(probs, models, methods, path):
    """Distribution of predicted probabilities: raw vs calibrated."""
    fig, axes = plt.subplots(len(methods), len(models), figsize=(3.6 * len(models), 2.4 * len(methods)),
                             sharex=True, sharey="col")
    for i, method in enumerate(methods):
        for j, model in enumerate(models):
            ax = axes[i][j]
            ax.hist(probs[(model, method)], bins=30, range=(0, 1), color=f"C{i}", alpha=0.8)
            if i == 0:
                ax.set_title(model)
            if j == 0:
                ax.set_ylabel(method)
    for ax in axes[-1]:
        ax.set_xlabel("Predicted probability")
    fig.suptitle("Distribution of predicted probabilities")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_metric_bars(results, path, metrics=("ECE", "Brier", "LogLoss")):
    """Grouped bars of each metric by model and calibration method (lower is better)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 3.8))
    for ax, metric in zip(axes, metrics):
        results.pivot(index="Model", columns="Method", values=metric)[
            list(dict.fromkeys(results["Method"]))].plot.bar(ax=ax, rot=20, legend=False)
        ax.set_title(f"{metric} (lower is better)")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
