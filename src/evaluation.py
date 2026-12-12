"""Evaluation, threshold tuning, and model interpretation functions."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    auc,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def threshold_tune_model(y_true, y_proba, threshold_min=0.01, threshold_max=0.99, step=0.01):
    """Find the threshold that maximizes F1 for the positive class."""
    thresholds = np.arange(threshold_min, threshold_max + step / 2, step)
    f1_scores = [
        f1_score(y_true, y_proba >= threshold, zero_division=0)
        for threshold in thresholds
    ]
    best_idx = int(np.argmax(f1_scores))

    return {
        "threshold": thresholds[best_idx],
        "f1": f1_scores[best_idx],
        "thresholds": thresholds,
        "f1_scores": f1_scores,
    }


def compute_metrics(y_true, y_proba, y_pred=None, threshold=0.5):
    """Compute fixed and tuned-threshold classification metrics."""
    y_pred_050 = y_proba >= 0.5
    y_pred_tuned = y_proba >= threshold if y_pred is None else y_pred

    metrics = {
        "precision_050": precision_score(y_true, y_pred_050, zero_division=0),
        "recall_050": recall_score(y_true, y_pred_050, zero_division=0),
        "f1_050": f1_score(y_true, y_pred_050, zero_division=0),
        "precision_tuned": precision_score(y_true, y_pred_tuned, zero_division=0),
        "recall_tuned": recall_score(y_true, y_pred_tuned, zero_division=0),
        "f1_tuned": f1_score(y_true, y_pred_tuned, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "log_loss": log_loss(y_true, y_proba),
        "brier_score": brier_score_loss(y_true, y_proba),
        "threshold": threshold,
    }
    metrics.update({
        "precision": metrics["precision_tuned"],
        "recall": metrics["recall_tuned"],
        "f1": metrics["f1_tuned"],
    })
    return metrics


def extract_odds_ratios(model, feature_names_out=None):
    """Extract odds ratios from a fitted logistic model or its full pipeline."""
    if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
        feature_names_out = model.named_steps["preprocessor"].get_feature_names_out()
        model = model.steps[-1][1]

    if feature_names_out is None:
        feature_names_out = [f"feat_{index}" for index in range(len(model.coef_[0]))]

    coefficients = model.coef_[0]
    frame = pd.DataFrame({
        "feature": feature_names_out,
        "coef": coefficients,
        "odds_ratio": np.exp(coefficients),
    })
    increasing = frame[frame["odds_ratio"] > 1].sort_values(
        "odds_ratio",
        ascending=False,
    )
    decreasing = frame[frame["odds_ratio"] < 1].sort_values(
        "odds_ratio",
        ascending=True,
    )
    return {"all": frame, "increasing": increasing, "decreasing": decreasing}


def get_curve_points(y_true, y_proba):
    """Return ROC and precision-recall curve coordinates and thresholds."""
    false_positive_rate, true_positive_rate, roc_thresholds = roc_curve(
        y_true,
        y_proba,
    )
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_proba)
    return {
        "false_positive_rate": false_positive_rate,
        "true_positive_rate": true_positive_rate,
        "roc_thresholds": roc_thresholds,
        "precision": precision,
        "recall": recall,
        "pr_thresholds": pr_thresholds,
    }


def plot_roc_pr_curves(models_dict, X_test, y_test, test_proba_dict, title_suffix=""):
    """Plot ROC and precision-recall curves for multiple models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(models_dict)))

    for (model_name, _), color in zip(models_dict.items(), colors):
        points = get_curve_points(y_test, test_proba_dict[model_name])
        roc_auc = auc(
            points["false_positive_rate"],
            points["true_positive_rate"],
        )
        pr_auc = auc(points["recall"], points["precision"])
        ax1.plot(
            points["false_positive_rate"],
            points["true_positive_rate"],
            label=f"{model_name} (AUC={roc_auc:.3f})",
            color=color,
            lw=2,
        )
        ax2.plot(
            points["recall"],
            points["precision"],
            label=f"{model_name} (AUC={pr_auc:.3f})",
            color=color,
            lw=2,
        )

    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title(f"ROC Curves - Test Set {title_suffix}")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"Precision-Recall Curves - Test Set {title_suffix}")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, model_name="Model", threshold=0.5):
    """Plot a binary-classification confusion matrix."""
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(image, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predict No Default", "Predict Default"])
    ax.set_yticklabels(["Actual No Default", "Actual Default"])
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.set_title(f"Confusion Matrix - {model_name}\n(Threshold={threshold:.2f})")

    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                matrix[row, column],
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "black",
                fontsize=14,
            )

    plt.tight_layout()
    return fig, matrix
