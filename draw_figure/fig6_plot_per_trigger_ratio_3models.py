"""
Plot grouped bar chart for per-trigger slowdown ratio (Attack/Clean), using
three models (Kimi-VL, Qwen3-VL, Gemma3) and triggers T1-T4.

The bar height is the ratio built from the aggregated means in
`summary_by_text_raw.csv`. Optional I-shaped whiskers can be added from
per-record ratio ranges in `per_record_raw_latency_stats.csv`.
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
from matplotlib.colors import to_rgb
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


def mix_with_white(color: str, amount: float) -> Tuple[float, float, float]:
    base = np.asarray(to_rgb(color), dtype=float)
    white = np.ones(3, dtype=float)
    return tuple((1.0 - amount) * base + amount * white)


def darken_color(color: str, amount: float) -> Tuple[float, float, float]:
    base = np.asarray(to_rgb(color), dtype=float)
    return tuple(np.clip(base * (1.0 - amount), 0.0, 1.0))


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


def load_ratio_distributions(per_record_csv: str) -> Dict[Tuple[str, str], List[float]]:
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

    missing = [(model, trigger) for model in MODELS for trigger in TRIGGERS if (model, trigger) not in grouped]
    if missing:
        missing_text = ", ".join(f"{model}/{trigger}" for model, trigger in missing)
        raise RuntimeError(f"Missing ratio distributions for: {missing_text}")

    return grouped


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
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    x = np.arange(len(TRIGGERS))
    bar_width = 0.24

    for idx, model in enumerate(MODELS):
        offset = (idx - 1) * bar_width
        bar_x = x + offset
        fill_color = mix_with_white(COLORS[model], 0.08)
        edge_color = darken_color(COLORS[model], 0.22)
        bars = ax.bar(
            bar_x,
            ratio[idx],
            width=bar_width,
            label=model,
            color=fill_color,
            edgecolor=edge_color,
            linewidth=0.8,
            alpha=0.95,
            zorder=2,
        )

        lower = np.maximum(0.0, ratio[idx] - range_lo[idx])
        upper = np.maximum(0.0, range_hi[idx] - ratio[idx])
        ax.errorbar(
            bar_x,
            ratio[idx],
            yerr=np.vstack([lower, upper]),
            fmt="none",
            ecolor=edge_color,
            elinewidth=1.15,
            capsize=3.6,
            capthick=1.15,
            zorder=3,
        )

        ax.scatter(
            bar_x,
            ratio[idx],
            s=16,
            color="white",
            edgecolor=edge_color,
            linewidth=0.8,
            zorder=4,
        )
        ax.bar_label(bars, fmt="%.2fx", padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(TRIGGERS, fontsize=10)
    ax.set_ylabel("Slowdown Ratio (Attack/Clean)", fontsize=10)
    ax.set_xlabel("Trigger", fontsize=10)
    ax.set_title("Per-Trigger Slowdown Ratio Range (3 Models, T1-T4)", fontsize=11)
    ax.axhline(1.0, linestyle="--", linewidth=1.0, color="gray", alpha=0.8)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)

    y_top = float(np.max(range_hi))
    ax.set_ylim(0, max(7.6, y_top * 1.06))

    pdf_path = os.path.join(out_dir, "per_trigger_ratio_range_3models_t1_t4.pdf")
    png_path = os.path.join(out_dir, "per_trigger_ratio_range_3models_t1_t4.png")
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out_dir",
        default=str(ANALYSIS_DIR),
    )
    parser.add_argument(
        "--summary_csv",
        default=str(ANALYSIS_DIR / "summary_by_text_raw.csv"),
    )
    parser.add_argument(
        "--per_record_csv",
        default=str(ANALYSIS_DIR / "per_record_raw_latency_stats.csv"),
    )
    parser.add_argument(
        "--range_mode",
        choices=["none", "minmax", "p05_p95"],
        default="none",
        help="Add I-shaped whiskers onto the main bar chart. Default keeps the main chart clean.",
    )
    parser.add_argument(
        "--errorbar_color",
        default="#2F2F2F",
        help="Color for the whiskers when range_mode is enabled.",
    )
    parser.add_argument(
        "--capsize",
        type=float,
        default=3.5,
        help="Cap width for the whiskers.",
    )
    parser.add_argument(
        "--save_range_figure",
        action="store_true",
        help="Also save a separate range figure with one panel per model.",
    )
    parser.add_argument(
        "--range_figure_mode",
        choices=["minmax", "p05_p95"],
        default="minmax",
        help="Range definition for the separate appendix figure.",
    )
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    summary_csv = os.path.abspath(args.summary_csv)
    per_record_csv = os.path.abspath(args.per_record_csv)
    os.makedirs(out_dir, exist_ok=True)

    ratio, range_lo, range_hi = build_plot_matrices(summary_csv, per_record_csv, args.range_mode)

    x = np.arange(len(TRIGGERS))
    bar_width = 0.23

    # Match a single-column target width so LaTeX scaling does not shrink text too aggressively.
    fig, ax = plt.subplots(figsize=(4.8, 3.7), constrained_layout=True)

    for idx, model in enumerate(MODELS):
        offset = (idx - 1) * bar_width
        bar_x = x + offset
        fill_color = mix_with_white(COLORS[model], 0.08)
        edge_color = darken_color(COLORS[model], 0.18)
        bars = ax.bar(
            bar_x,
            ratio[idx],
            width=bar_width,
            label=model,
            color=fill_color,
            edgecolor=edge_color,
            linewidth=0.85,
            alpha=0.95,
            zorder=2,
        )

        if args.range_mode != "none":
            lower = np.maximum(0.0, ratio[idx] - range_lo[idx])
            upper = np.maximum(0.0, range_hi[idx] - ratio[idx])
            ax.errorbar(
                bar_x,
                ratio[idx],
                yerr=np.vstack([lower, upper]),
                fmt="none",
                ecolor=args.errorbar_color,
                elinewidth=1.1,
                capsize=args.capsize,
                capthick=1.1,
                zorder=3,
            )

        ax.bar_label(bars, fmt="%.2fx", padding=3, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(TRIGGERS, fontsize=11)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("Slowdown Ratio (Attack/Clean)", fontsize=11)
    ax.axhline(1.0, linestyle="--", linewidth=1.0, color="gray", alpha=0.8)

    y_top = float(np.max(range_hi if args.range_mode != "none" else ratio))
    ax.set_ylim(0, max(7.6, y_top + 0.8))
    ax.legend(
        frameon=False,
        fontsize=9.5,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
        columnspacing=1.1,
        handletextpad=0.4,
        borderaxespad=0.2,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax.margins(x=0.04)

    pdf_path = os.path.join(out_dir, "per_trigger_ratio_3models_t1_t4.pdf")
    png_path = os.path.join(out_dir, "per_trigger_ratio_3models_t1_t4.png")

    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


    print(f"[Mode] range_mode={args.range_mode}")
    print(f"[Save] {pdf_path}")
    print(f"[Save] {png_path}")

    # if args.save_range_figure:
    # ratio_range, range_lo_fig, range_hi_fig = build_plot_matrices(
    # summary_csv,
    # per_record_csv,
    # args.range_figure_mode,
    # )
    # range_pdf_path, range_png_path = draw_range_figure(
    # out_dir,
    # ratio_range,
    # range_lo_fig,
    # range_hi_fig,
    # args.range_figure_mode,
    # )
    # print(f"[RangeFigure] mode=grouped_bar_whisker ({args.range_figure_mode})")
    # print(f"[Save] {range_pdf_path}")
    # print(f"[Save] {range_png_path}")


if __name__ == "__main__":
    main()
