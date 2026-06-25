"""Export the latest training curves for Ultra-Light and Balanced as vector PDFs.

Run inside the Airflow container:
    python /opt/airflow/scripts/export_latest_training_metrics.py

The latest model is selected independently for each mode by model_registry.created_at.
Only models matching --model-type are considered; missing data is reported explicitly.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

for app_path in ("/opt/airflow", "/app"):
    if app_path not in sys.path:
        sys.path.insert(0, app_path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, PercentFormatter

from common.io import db


MODES = ("ultra_light", "balanced")
MODE_LABELS = {"ultra_light": "Ultra-Light", "balanced": "Balanced"}
COLORS = {
    "train_loss": "#ef5b78",
    "val_loss": "#2f9ddd",
    "train_accuracy": "#35b5b2",
    "val_accuracy": "#8457f5",
    "train_f1": "#ff9138",
    "val_f1": "#f5bd3d",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the latest train/validation metrics for both model modes."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/opt/airflow/data/reports/training_metrics"),
        help="Directory for generated PDF files.",
    )
    parser.add_argument(
        "--model-type",
        default="fusion_gated",
        help="Exact model_registry.model_type to plot (default: fusion_gated).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="Modes to export.",
    )
    return parser.parse_args()


def load_latest_model(mode: str, model_type: str) -> Dict:
    rows = db.execute(
        """
        SELECT id, mode, model_type, version, metrics, created_at,
               best_epoch, total_epochs, training_time_seconds
        FROM model_registry
        WHERE mode = %s AND model_type = %s
        ORDER BY created_at DESC, id DESC
        LIMIT 1
        """,
        (mode, model_type),
        fetch=True,
    )
    if not rows:
        raise RuntimeError(f"No {model_type} model found for mode={mode}")
    return dict(rows[0])


def load_epoch_metrics(model_id: int) -> List[Dict]:
    rows = db.execute(
        """
        SELECT epoch, split, loss, accuracy, f1
        FROM training_metrics
        WHERE model_id = %s AND split IN ('train', 'val')
        ORDER BY epoch ASC, split ASC
        """,
        (model_id,),
        fetch=True,
    )
    by_epoch: Dict[int, Dict] = {}
    for row in rows or []:
        epoch = int(row["epoch"])
        by_epoch.setdefault(epoch, {"epoch": epoch})[row["split"]] = dict(row)

    incomplete = [
        epoch for epoch, values in by_epoch.items()
        if "train" not in values or "val" not in values
    ]
    if incomplete:
        raise RuntimeError(
            f"Model {model_id} has incomplete train/val metrics at epochs: {incomplete}"
        )
    if not by_epoch:
        raise RuntimeError(f"Model {model_id} has no train/val metrics")
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def style_axis(axis, title: str, epochs: List[int], percent: bool = False) -> None:
    axis.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=14)
    axis.set_xlabel("Epoch")
    axis.set_xlim(min(epochs), max(epochs))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(True, color="#c8ced8", alpha=0.48, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#aeb7c6")
    axis.tick_params(colors="#667085", labelsize=8)
    if percent:
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))


def plot_pair(axis, epochs: List[int], train: List[float], val: List[float],
              train_label: str, val_label: str, train_color: str, val_color: str) -> None:
    axis.plot(
        epochs, train, label=train_label, color=train_color, linewidth=2.2,
        marker="o", markersize=4, markerfacecolor="white", markeredgewidth=1.3,
    )
    axis.plot(
        epochs, val, label=val_label, color=val_color, linewidth=2.2,
        marker="o", markersize=4, markerfacecolor="white", markeredgewidth=1.3,
    )
    axis.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8
    )


def create_model_figure(model: Dict, rows: List[Dict]):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.facecolor": "#f8fafc",
        "figure.facecolor": "white",
    })
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.1))
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.13, top=0.88, wspace=0.22)

    plot_specs = (
        ("loss", "Loss Over Epochs", "Train Loss", "Validation Loss", False),
        ("accuracy", "Accuracy Over Epochs", "Train Accuracy", "Validation Accuracy", True),
        ("f1", "F1 Score Over Epochs", "Train F1", "Validation F1", True),
    )
    for axis, (metric, title, train_label, val_label, percent) in zip(axes, plot_specs):
        style_axis(axis, title, epochs, percent=percent)
        plot_pair(
            axis,
            epochs,
            [row["train"][metric] for row in rows],
            [row["val"][metric] for row in rows],
            train_label,
            val_label,
            COLORS[f"train_{metric}"],
            COLORS[f"val_{metric}"],
        )

    return fig


def main() -> None:
    args = parse_args()
    failures = []
    figures = []
    try:
        for mode in args.modes:
            try:
                model = load_latest_model(mode, args.model_type)
                rows = load_epoch_metrics(model["id"])
                figures.append((mode, model, rows, create_model_figure(model, rows)))
                print(
                    f"Loaded {MODE_LABELS[mode]} model_id={model['id']} "
                    f"({len(rows)} epochs)"
                )
            except Exception as exc:
                failures.append(f"{mode}: {exc}")
    finally:
        db.close()

    if failures:
        for _, _, _, figure in figures:
            plt.close(figure)
        raise SystemExit("Failed to export metrics:\n- " + "\n- ".join(failures))

    output_path = args.output_dir / "training_metrics_latest.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(
        output_path,
        metadata={
            "Title": "Latest Training Metrics - Ultra-Light and Balanced",
            "Subject": f"Latest {args.model_type} training runs",
        },
    ) as pdf:
        for _, _, _, figure in figures:
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)
    print(f"Exported {len(figures)} pages -> {output_path}")


if __name__ == "__main__":
    main()
