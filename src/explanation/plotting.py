"""Plot helpers for SHAP global and local explanations.

Plots are descriptive of model attributions only. Titles avoid clinical
claims or fabricated interpretations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

from explanation.service import GlobalImportance, LocalExplanation


def save_global_importance_plot(
    importance: GlobalImportance,
    output_path: str | Path,
    *,
    top_n: int = 20,
    title: str = "Mean |SHAP| by feature",
) -> Path:
    """Save a horizontal bar chart of mean absolute SHAP values.

    Parameters
    ----------
    importance:
        Output of ``ExplanationService.global_importance``.
    output_path:
        Destination image path (``.png`` recommended).
    top_n:
        Maximum number of features to display.
    title:
        Plot title (must remain non-clinical / non-causal).
    """
    frame = importance.as_dataframe().head(top_n).iloc[::-1]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(frame))))
    ax.barh(frame["feature"], frame["mean_abs_shap"], color="#4C78A8")
    ax.set_xlabel("Mean |SHAP| value")
    ax.set_ylabel("Feature (transformed space)")
    ax.set_title(title)
    ax.annotate(
        "Model attribution only — not clinical advice",
        xy=(0.99, 0.01),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def save_local_explanation_plot(
    explanation: LocalExplanation,
    output_path: str | Path,
    *,
    top_n: int = 15,
    title: str | None = None,
) -> Path:
    """Save a local SHAP contribution bar chart for one prediction.

    Parameters
    ----------
    explanation:
        Output of ``ExplanationService.explain_instance``.
    output_path:
        Destination image path.
    top_n:
        Maximum number of features to display.
    title:
        Optional custom title. Defaults to a neutral, non-clinical label.
    """
    frame = explanation.as_dataframe().head(top_n).iloc[::-1]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if title is None:
        title = (
            f"Local SHAP values for row {explanation.row_index} "
            f"(P(churn)={explanation.model_probability:.3f})"
        )

    colors = np.where(frame["shap_value"] >= 0, "#E45756", "#4C78A8")
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(frame))))
    ax.barh(frame["feature"], frame["shap_value"], color=colors)
    ax.axvline(0.0, color="#333333", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on model output for churn class)")
    ax.set_ylabel("Feature (transformed space)")
    ax.set_title(title)
    ax.annotate(
        "Positive = toward churn class in the model — not a clinical diagnosis",
        xy=(0.99, 0.01),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
