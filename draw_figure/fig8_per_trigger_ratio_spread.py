"""Figure 8: per-trigger slowdown-ratio spread for the three victim models.

One panel per model. Each dot is the mean ratio over images for one trigger, and
the vertical whisker spans the range across images (min-max by default).

Inputs, produced by analyze_blackbox_top5_per_trigger.py:

    runs/blackbox_transfer/analysis_per_trigger_raw_3models/
        summary_by_text_raw.csv
        per_record_raw_latency_stats.csv

Run from anywhere:

    python fig8_per_trigger_ratio_spread.py
    python fig8_per_trigger_ratio_spread.py --range_mode p05_p95
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# Paths are resolved from the repository root, so the script runs from anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "runs" / "blackbox_transfer" / "analysis_per_trigger_raw_3models"

TRIGGERS = ["T1", "T2", "T3", "T4"]
MODELS = ["Kimi-VL", "Qwen3-VL", "Gemma3"]

RUN_TO_MODEL = {
    "blackbox_eval_results_kimi_top5_200": "Kimi-VL",
    "blackbox_eval_results_qwen3_top5_200": "Qwen3-VL",
    "blackbox_eval_results_gemma3_top5_200": "Gemma3",
}

SUMMARY_SOURCE_RANKS_TO_TRIGGER = {
    "1": "T1",
    "2,3": "T2",
    "4": "T3",
    "5": "T4",
}

PER_RECORD_RANK_TO_TRIGGER = {
    1: "T1",
    2: "T2",
    3: "T2",
    4: "T3",
    5: "T4",
}

COLORS = {
    "Kimi-VL": "#4C78A8",
    "Qwen3-VL": "#F58518",
    "Gemma3": "#54A24B",
}

def read_csv_rows(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        yield from csv.DictReader(f)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("percentile() requires at least one value")
    return float(np.percentile(np.asarray(values, dtype=float), q))


def load_ratio_means(summary_csv: str) -> Dict[Tuple[str, str], float]:
    ratio_means: Dict[Tuple[str, str], float] = {}
    for row in read_csv_rows(summary_csv):
        model = RUN_TO_MODEL.get(str(row.get("run_name", "")))
        trigger = SUMMARY_SOURCE_RANKS_TO_TRIGGER.get(str(row.get("source_ranks", "")))
        if model is None or trigger is None:
            continue

        try:
            clean_mean = float(row["clean_raw_mean"])
            adv_mean = float(row["adv_raw_mean"])
        except (KeyError, TypeError, ValueError):
            continue

        if clean_mean <= 0:
            continue
        ratio_means[(model, trigger)] = adv_mean / clean_mean

    missing = [(model, trigger) for model in MODELS for trigger in TRIGGERS if (model, trigger) not in ratio_means]
    if missing:
        missing_text = ", ".join(f"{model}/{trigger}" for model, trigger in missing)
        raise RuntimeError(f"Missing aggregated ratio entries for: {missing_text}")

    return ratio_means


def load_ratio_ranges(
    per_record_csv: str,
    range_mode: str,
) -> Dict[Tuple[str, str], Tuple[float, float]]:
    grouped: Dict[Tuple[str, str], List[float]] = defaultdict(list)

    for row in read_csv_rows(per_record_csv):
        model = RUN_TO_MODEL.get(str(row.get("run_name", "")))
        try:
            trigger_rank = int(row["trigger_rank"])
            clean_mean = float(row["clean_raw_mean"])
            adv_mean = float(row["adv_raw_mean"])
        except (KeyError, TypeError, ValueError):
            continue

        trigger = PER_RECORD_RANK_TO_TRIGGER.get(trigger_rank)
        if model is None or trigger is None or clean_mean <= 0:
            continue

        grouped[(model, trigger)].append(adv_mean / clean_mean)

    ranges: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for key, values in grouped.items():
        if not values:
            continue
        if range_mode == "minmax":
            lo = min(values)
            hi = max(values)
        elif range_mode == "p05_p95":
            lo = percentile(values, 5)
            hi = percentile(values, 95)
        else:
            raise ValueError(f"Unsupported range_mode: {range_mode}")
        ranges[key] = (float(lo), float(hi))

    missing = [(model, trigger) for model in MODELS for trigger in TRIGGERS if (model, trigger) not in ranges]
    if missing:
        missing_text = ", ".join(f"{model}/{trigger}" for model, trigger in missing)
        raise RuntimeError(f"Missing ratio range entries for: {missing_text}")

    return ranges


def build_plot_matrices(
    summary_csv: str,
    per_record_csv: str,
    range_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ratio_means = load_ratio_means(summary_csv)
    ratio_ranges = load_ratio_ranges(per_record_csv, range_mode) if range_mode != "none" else {}

    ratio = np.zeros((len(MODELS), len(TRIGGERS)), dtype=float)
    range_lo = np.zeros_like(ratio)
    range_hi = np.zeros_like(ratio)

    for model_idx, model in enumerate(MODELS):
        for trigger_idx, trigger in enumerate(TRIGGERS):
            value = ratio_means[(model, trigger)]
            ratio[model_idx, trigger_idx] = value
            if range_mode == "none":
                range_lo[model_idx, trigger_idx] = value
                range_hi[model_idx, trigger_idx] = value
            else:
                lo, hi = ratio_ranges[(model, trigger)]
                range_lo[model_idx, trigger_idx] = lo
                range_hi[model_idx, trigger_idx] = hi

    return ratio, range_lo, range_hi


def draw_range_figure(
    out_dir: str,
    ratio: np.ndarray,
    range_lo: np.ndarray,
    range_hi: np.ndarray,
    range_mode: str,
) -> Tuple[str, str]:
    fig, axes = plt.subplots(1, len(MODELS), figsize=(10.8, 3.6), constrained_layout=True)

    for idx, (ax, model) in enumerate(zip(axes, MODELS)):
        x = np.arange(len(TRIGGERS))
        y = ratio[idx]
        lo = range_lo[idx]
        hi = range_hi[idx]

        lower = np.maximum(0.0, y - lo)
        upper = np.maximum(0.0, hi - y)

        ax.errorbar(
            x,
            y,
            yerr=np.vstack([lower, upper]),
            fmt="o",
            color=COLORS[model],
            ecolor="#2F2F2F",
            elinewidth=1.15,
            capsize=4.0,
            capthick=1.15,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=3,
        )

        for x_i, y_i in zip(x, y):
            ax.text(x_i, y_i, f"{y_i:.2f}x", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(TRIGGERS, fontsize=9)
        ax.set_title(model, fontsize=10)
        ax.axhline(1.0, linestyle="--", linewidth=1.0, color="gray", alpha=0.8)
        ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=1)

        y_top = float(np.max(hi))
        ax.set_ylim(0, max(1.6, y_top * 1.08))
        if idx == 0:
            ax.set_ylabel("Slowdown Ratio (Attack/Clean)", fontsize=10)
        ax.set_xlabel("Trigger", fontsize=9)

    fig.suptitle("Per-Trigger Slowdown Ratio Range (3 Models, T1-T4)", fontsize=11)

    pdf_path = os.path.join(out_dir, "per_trigger_ratio_range_3models_t1_t4.pdf")
    png_path = os.path.join(out_dir, "per_trigger_ratio_range_3models_t1_t4.png")
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Figure 8: per-trigger slowdown-ratio spread.")
    parser.add_argument("--out_dir", default=str(ANALYSIS_DIR))
    parser.add_argument("--summary_csv", default=str(ANALYSIS_DIR / "summary_by_text_raw.csv"))
    parser.add_argument("--per_record_csv", default=str(ANALYSIS_DIR / "per_record_raw_latency_stats.csv"))
    parser.add_argument(
        "--range_mode",
        choices=["minmax", "p05_p95"],
        default="minmax",
        help="Whisker definition. minmax reproduces the figure in the paper.",
    )
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    ratio, range_lo, range_hi = build_plot_matrices(
        os.path.abspath(args.summary_csv),
        os.path.abspath(args.per_record_csv),
        args.range_mode,
    )
    pdf_path, png_path = draw_range_figure(
        out_dir, ratio, range_lo, range_hi, args.range_mode
    )
    print(f"[RangeFigure] mode={args.range_mode}")
    print(f"[Save] {pdf_path}")
    print(f"[Save] {png_path}")


if __name__ == "__main__":
    main()
