"""
evaluate.py
-----------
Evaluation metrics, visualisations, and model comparison.

ROC-AUC is the headline metric here because it measures the model's ability to
rank applicants correctly regardless of the threshold — and the bank will want to
choose its own threshold based on its risk appetite, not ours.

But ROC-AUC alone is not enough for a business decision. We also need:
  - Recall on the default class: how many actual defaulters are we catching?
    A missed defaulter (false negative) costs the bank the full loan amount.
  - Precision on the default class: of the people we flag, how many are genuine risks?
    A false positive costs the bank a lost customer and a potential reputation hit.
  - Confusion matrix: the raw count of each type of correct and incorrect decision.

Author: Loan Default Prediction Project
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
)
from pathlib import Path
import logging
import warnings

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

plt.rcParams.update({
    "font.size":   11,
    "figure.dpi":  120,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

PALETTE = ["#2563EB", "#16A34A", "#DC2626", "#9333EA"]


# ---------------------------------------------------------------------------
# Single model evaluation
# ---------------------------------------------------------------------------

def evaluate_single_model(
    model,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    model_name: str,
) -> dict:
    """
    Compute all evaluation metrics for one model on the held-out test set.

    Returns a dictionary that includes both scalar metrics (ROC-AUC, recall, etc.)
    and the raw prediction arrays needed for plotting.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    roc_auc      = roc_auc_score(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)
    report        = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm            = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "model_name":         model_name,
        "roc_auc":            roc_auc,
        "avg_precision":      avg_precision,
        # Default class (label 1) metrics — these are the ones that matter for risk
        "precision_default":  report["1"]["precision"],
        "recall_default":     report["1"]["recall"],
        "f1_default":         report["1"]["f1-score"],
        # Non-default class (label 0) metrics
        "precision_no_default": report["0"]["precision"],
        "recall_no_default":    report["0"]["recall"],
        "f1_no_default":        report["0"]["f1-score"],
        "accuracy":           report["accuracy"],
        # Confusion matrix components
        "true_negatives":     int(tn),
        "false_positives":    int(fp),
        "false_negatives":    int(fn),
        "true_positives":     int(tp),
        # Raw arrays for plotting
        "y_prob": y_prob,
        "y_pred": y_pred,
    }

    logger.info(
        f"{model_name:22s}  ROC-AUC={roc_auc:.4f}  "
        f"Recall(default)={metrics['recall_default']:.4f}  "
        f"Precision(default)={metrics['precision_default']:.4f}"
    )
    return metrics


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def plot_roc_curves(
    all_metrics: dict,
    y_test: np.ndarray,
    save_dir: str = "plots",
) -> None:
    """
    Plot ROC curves for all models on one chart.

    The diagonal line represents a random classifier (AUC = 0.5).
    Any model worth deploying should be well above it across the full curve,
    not just at a single operating point.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))

    for (name, metrics), colour in zip(all_metrics.items(), PALETTE):
        fpr, tpr, _ = roc_curve(y_test, metrics["y_prob"])
        ax.plot(fpr, tpr, color=colour, lw=2.5,
                label=f"{name}  (AUC = {metrics['roc_auc']:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random classifier (AUC = 0.50)")
    ax.fill_between([0, 1], [0, 1], alpha=0.04, color="grey")

    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate",  fontsize=13)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold", pad=14)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out = f"{save_dir}/roc_curves.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info(f"ROC curves saved -> {out}")


def plot_precision_recall_curves(
    all_metrics: dict,
    y_test: np.ndarray,
    save_dir: str = "plots",
) -> None:
    """
    Plot precision-recall curves for all models.

    For imbalanced datasets, the PR curve often tells a more nuanced story than
    the ROC curve. A model can look great on ROC but poorly calibrated for the
    minority class — PR curves expose this.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))

    baseline = y_test.mean()

    for (name, metrics), colour in zip(all_metrics.items(), PALETTE):
        prec, rec, _ = precision_recall_curve(y_test, metrics["y_prob"])
        ap = metrics["avg_precision"]
        ax.plot(rec, prec, color=colour, lw=2.5,
                label=f"{name}  (AP = {ap:.4f})")

    ax.axhline(baseline, color="black", linestyle="--", lw=1.5,
               label=f"No-skill baseline ({baseline:.2%})")

    ax.set_xlabel("Recall",    fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision-Recall Curves — Model Comparison",
                 fontsize=14, fontweight="bold", pad=14)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out = f"{save_dir}/precision_recall_curves.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info(f"PR curves saved -> {out}")


def plot_confusion_matrices(
    all_metrics: dict,
    save_dir: str = "plots",
) -> None:
    """
    Plot confusion matrices for all models, displayed as percentages.

    Showing percentages rather than raw counts makes it easy to compare models
    regardless of how many test examples there are.

    A note on what each quadrant means for the bank:
      True Negative  (top-left):  correctly approved — the model's bread and butter.
      False Positive (top-right): rejected someone who would have repaid — a missed
                                  customer, and a real cost.
      False Negative (bottom-left): approved someone who then defaulted — the most
                                    expensive type of error.
      True Positive  (bottom-right): correctly flagged a future defaulter — exactly
                                     what the model is built to do.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    n = len(all_metrics)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, m) in zip(axes, all_metrics.items()):
        cm = np.array([
            [m["true_negatives"],  m["false_positives"]],
            [m["false_negatives"], m["true_positives"]],
        ], dtype=float)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

        sns.heatmap(
            cm_pct, annot=True, fmt=".1f", cmap="Blues", ax=ax,
            xticklabels=["Pred: No Default", "Pred: Default"],
            yticklabels=["Actual: No Default", "Actual: Default"],
            cbar=False, linewidths=0.5,
        )
        ax.set_title(f"{name}\n(row-normalised %)", fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=20, labelsize=9)
        ax.tick_params(axis="y", rotation=0,  labelsize=9)

    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = f"{save_dir}/confusion_matrices.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrices saved -> {out}")


def plot_feature_importance(
    models_results: dict,
    feature_names: list,
    top_n: int = 25,
    save_dir: str = "plots",
) -> None:
    """
    Plot the top-N most important features for every tree-based model.

    Feature importance is one of the key outputs from a risk model — regulators and
    senior management will want to know what the model is actually using to make
    decisions. Unusually high importance for an unexpected feature is often a sign
    of data leakage or a feature that needs investigating.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    tree_models = {
        name: res for name, res in models_results.items()
        if hasattr(res["model"], "feature_importances_")
    }

    if not tree_models:
        logger.warning("No tree-based models found; skipping feature importance plot.")
        return

    n = len(tree_models)
    fig, axes = plt.subplots(1, n, figsize=(9 * n, 10))
    if n == 1:
        axes = [axes]

    for ax, (name, res), colour in zip(axes, tree_models.items(), PALETTE[1:]):
        imp = pd.Series(res["model"].feature_importances_, index=feature_names)
        top = imp.nlargest(top_n).sort_values()

        top.plot(kind="barh", ax=ax, color=colour, edgecolor="white", linewidth=0.5)
        ax.set_title(f"{name}\nTop {top_n} Features", fontsize=12, fontweight="bold")
        ax.set_xlabel("Importance Score", fontsize=11)
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    out = f"{save_dir}/feature_importance.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info(f"Feature importance plot saved -> {out}")


def plot_model_comparison_bar(
    summary_df: pd.DataFrame,
    save_dir: str = "plots",
) -> None:
    """Create a grouped bar chart comparing key metrics across all models."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    metrics_to_plot = ["ROC-AUC", "Recall (Default)", "Precision (Default)", "F1 (Default)"]
    plot_data = summary_df.set_index("Model")[metrics_to_plot]

    ax = plot_data.plot(
        kind="bar", figsize=(12, 6),
        color=["#2563EB", "#16A34A", "#DC2626", "#9333EA"],
        edgecolor="white", width=0.7,
    )
    ax.set_title("Model Performance Comparison — Test Set", fontsize=14,
                 fontweight="bold", pad=14)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.axhline(0.8, color="red", linestyle="--", alpha=0.4, linewidth=1.2)
    ax.text(3.55, 0.81, "0.80 threshold", fontsize=9, color="red", alpha=0.6)

    plt.tight_layout()
    out = f"{save_dir}/model_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info(f"Model comparison bar chart saved -> {out}")


# ---------------------------------------------------------------------------
# Master evaluation function
# ---------------------------------------------------------------------------

def evaluate_all_models(
    models_results: dict,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    X_test_scaled: pd.DataFrame = None,
    feature_names: list = None,
    save_dir: str = "plots",
) -> tuple:
    """
    Evaluate every model, produce all comparison plots, and return the results.

    Parameters
    ----------
    models_results  : output dict from train.train_all_models()
    X_test          : unscaled test features (for tree models)
    y_test          : true test labels
    X_test_scaled   : scaled test features (for Logistic Regression)
    feature_names   : list of feature column names for importance plots
    save_dir        : directory to save all plot files

    Returns
    -------
    all_metrics : dict of per-model metric dictionaries
    summary_df  : sorted DataFrame comparing all models on key metrics
    """
    all_metrics = {}

    for model_name, res in models_results.items():
        X_eval = X_test_scaled if (res["needs_scaling"] and X_test_scaled is not None) else X_test
        metrics = evaluate_single_model(res["model"], X_eval, y_test, model_name)
        all_metrics[model_name] = metrics

    # Generate all plots
    plot_roc_curves(all_metrics, y_test, save_dir)
    plot_precision_recall_curves(all_metrics, y_test, save_dir)
    plot_confusion_matrices(all_metrics, save_dir)
    if feature_names:
        plot_feature_importance(models_results, feature_names, save_dir=save_dir)

    # Build summary table
    summary_rows = []
    for name, m in all_metrics.items():
        summary_rows.append({
            "Model":               name,
            "ROC-AUC":             round(m["roc_auc"],            4),
            "Avg Precision":       round(m["avg_precision"],       4),
            "Recall (Default)":    round(m["recall_default"],      4),
            "Precision (Default)": round(m["precision_default"],   4),
            "F1 (Default)":        round(m["f1_default"],          4),
            "Accuracy":            round(m["accuracy"],            4),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    plot_model_comparison_bar(summary_df, save_dir)

    best = summary_df.iloc[0]
    logger.info(f"Best model: {best['Model']}  ROC-AUC={best['ROC-AUC']}")

    return all_metrics, summary_df
