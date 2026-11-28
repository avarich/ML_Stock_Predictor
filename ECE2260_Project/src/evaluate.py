"""Metrics, error inspection, and charts (README step 7)."""

import matplotlib

matplotlib.use("Agg")  # save charts to files without needing a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def evaluate_predictions(y_true, y_pred) -> dict:
    """Accuracy, per-class precision/recall/F1, confusion matrix."""
    labels = [0, 1]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": dict(zip(labels, precision.tolist())),
        "recall": dict(zip(labels, recall.tolist())),
        "f1": dict(zip(labels, f1.tolist())),
        "support": dict(zip(labels, support.tolist())),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def format_metrics(name: str, m: dict) -> str:
    """Readable text block for one model's metrics."""
    cm = m["confusion_matrix"]
    lines = [
        f"{name}",
        f"  accuracy           : {m['accuracy']:.3f}",
        "  class      precision  recall   f1     support",
    ]
    for label, text in [(0, "0 (down/flat)"), (1, "1 (up)       ")]:
        lines.append(
            f"  {text}  {m['precision'][label]:.3f}      {m['recall'][label]:.3f}    "
            f"{m['f1'][label]:.3f}  {int(m['support'][label])}"
        )
    lines += [
        "  confusion matrix (rows = actual, cols = predicted)",
        "             pred 0   pred 1",
        f"    actual 0   {cm[0][0]:>5}    {cm[0][1]:>5}",
        f"    actual 1   {cm[1][0]:>5}    {cm[1][1]:>5}",
    ]
    return "\n".join(lines)


def accuracy_by_period(test_df: pd.DataFrame, y_pred, freq: str = "Q") -> pd.DataFrame:
    """Accuracy of the predictions within each calendar period of the test set."""
    out = pd.DataFrame(
        {
            "Period": test_df["Date"].dt.to_period(freq).astype(str).to_numpy(),
            "correct": (test_df["Target"].to_numpy() == np.asarray(y_pred)).astype(int),
        }
    )
    grouped = out.groupby("Period")["correct"].agg(["mean", "count"])
    return grouped.rename(columns={"mean": "accuracy", "count": "days"}).reset_index()


def misclassified_examples(test_df: pd.DataFrame, y_pred, y_proba=None, n: int = 10):
    """Wrong predictions, most confident mistakes first when probabilities exist."""
    df = test_df[["Date", "Close", "Ret_1", "Target"]].copy()
    df["Predicted"] = np.asarray(y_pred)
    if y_proba is not None:
        df["P(up)"] = np.asarray(y_proba)
        df["confidence"] = (df["P(up)"] - 0.5).abs()
    wrong = df[df["Target"] != df["Predicted"]]
    if y_proba is not None:
        wrong = wrong.sort_values("confidence", ascending=False)
    return wrong.head(n)


GREEN = "#2e9e5b"
RED = "#d95757"
COLORS = ["#8c8c8c", "#2f6fdb"]  # first model (always up) = gray, second = blue


DISPLAY_NAMES = {
    "always guess up": "Baseline",
    "logistic regression": "Logistic Regression",
}


def save_confusion_matrices_plot(matrices: dict, path, display_names=None) -> None:
    """One picture per model showing how its guesses split into correct and wrong.

    Columns are what the model predicted (LOWER or HIGHER than the previous
    day). The top row is CORRECT guesses (all green) and the bottom row is
    WRONG guesses (all red). Each box shows how many test days landed in it and
    says in plain words what that means.
    """
    display_names = display_names or {}
    names = list(matrices)
    fig, axes = plt.subplots(1, len(names), figsize=(6.2 * len(names), 6.0))
    axes = np.atleast_1d(axes)
    titles = []
    for ax, name in zip(axes, names):
        cm = matrices[name]  # rows = what really happened, cols = what model said
        total = sum(sum(row) for row in cm)
        correct = cm[0][0] + cm[1][1]
        # (row, col) -> (count, plain-English meaning); correct row comes first
        boxes = {
            (0, 0): (cm[0][0], "predicted LOWER,\nand it went LOWER"),
            (0, 1): (cm[1][1], "predicted HIGHER,\nand it went HIGHER"),
            (1, 0): (cm[1][0], "predicted LOWER,\nbut it went HIGHER"),
            (1, 1): (cm[0][1], "predicted HIGHER,\nbut it went LOWER"),
        }
        for (r, c), (count, meaning) in boxes.items():
            ax.add_patch(
                plt.Rectangle(
                    (c, 1 - r), 1, 1, color=GREEN if r == 0 else RED, alpha=0.55
                )
            )
            ax.text(
                c + 0.5,
                1 - r + 0.66,
                str(count),
                ha="center",
                va="center",
                fontsize=28,
                fontweight="bold",
            )
            ax.text(
                c + 0.5,
                1 - r + 0.42,
                f"{count / total:.0%} of days",
                ha="center",
                va="center",
                fontsize=10,
            )
            ax.text(
                c + 0.5, 1 - r + 0.18, meaning, ha="center", va="center", fontsize=10
            )
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks(
            [0.5, 1.5],
            ["Model predicted\nLOWER", "Model predicted\nHIGHER"],
            fontsize=11,
        )
        ax.set_yticks([1.5, 0.5], ["CORRECT", "WRONG"], fontsize=12, fontweight="bold")
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # small, out-of-the-way score line, then the bold underlined model name above it
        ax.text(
            0.5,
            1.15,
            f"right on {correct} of {total} days ({correct / total:.1%})",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=9,
            color="#555555",
        )
        title = ax.text(
            0.5,
            1.21,
            display_names.get(name, name.title()),
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=16,
            fontweight="bold",
        )
        titles.append((ax, title))
    fig.text(
        0.5,
        0.01,
        "Green = correct guesses, red = wrong guesses.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    # matplotlib text has no underline option, so draw a line under each title
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, title in titles:
        box = title.get_window_extent(renderer).transformed(ax.transAxes.inverted())
        ax.plot(
            [box.x0, box.x1],
            [box.y0 - 0.006] * 2,
            transform=ax.transAxes,
            color="black",
            linewidth=1.5,
            clip_on=False,
        )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_overall_accuracy_plot(accuracies: dict, n_days: int, path) -> None:
    """Simple bar chart: overall test accuracy for each model."""
    names = list(accuracies)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(names, [accuracies[n] for n in names], color=COLORS[: len(names)])
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            0.03,  # near the bottom, so the 50% line never runs through it
            f"{bar.get_height():.1%}",
            ha="center",
            va="bottom",
            color="white",
            fontsize=14,
            fontweight="bold",
        )
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.text(len(names) - 0.5, 0.512, "coin flip = 50%", ha="right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Days guessed correctly")
    ax.set_title(f"Overall accuracy on the {n_days} test days", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_period_accuracy_plot(period_tables: dict, path) -> None:
    """Grouped bars: accuracy in each quarter of the test period, per model."""
    names = list(period_tables)
    first = period_tables[names[0]]
    labels = [f"{p}\n({d} days)" for p, d in zip(first["Period"], first["days"])]
    x = np.arange(len(labels))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, name in enumerate(names):
        bars = ax.bar(
            x + k * width,
            period_tables[name]["accuracy"],
            width,
            label=name,
            color=COLORS[k % len(COLORS)],
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                0.03,  # near the bottom, so the 50% line never runs through it
                f"{bar.get_height():.0%}",
                ha="center",
                va="bottom",
                color="white",
                fontsize=11,
                fontweight="bold",
            )
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.text(
        x[-1] + width * len(names), 0.512, "coin flip = 50%", ha="right", fontsize=9
    )
    ax.set_xticks(x + width * (len(names) - 1) / 2, labels)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Days guessed correctly")
    ax.set_title("Accuracy in each quarter of the test period", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.5,
        0.005,
        "Quarters with fewer days are noisier (one wrong day moves the bar more).",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
