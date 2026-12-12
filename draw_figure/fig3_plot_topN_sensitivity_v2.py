import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Paths are resolved from the repository root, so the script runs from anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = Path(__file__).resolve().parent


# try:
#     import seaborn as sns
#
#     plt.style.use("seaborn-v0_8-whitegrid")
#     HAS_SEABORN = True
# except ImportError:
#     plt.style.use("ggplot")
#     HAS_SEABORN = False

try:
    import seaborn as sns
    plt.style.use("seaborn-v0_8-whitegrid")
    HAS_SEABORN = True
except ImportError:
    plt.style.use("default")
    HAS_SEABORN = False

JSON_PATH = str(REPO_ROOT / "runs" / "calibration_experiment_v1" / "topN_sensitivity.json")
DELTA = 50
STABILITY_TH = 0.8
SELECTED_S = 150

# Single-column friendly styling.
mpl.rcParams.update(
    {
        "font.size": 10.5,
        "axes.labelsize": 12.5,
        "axes.titlesize": 12.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

SHOW_TITLE = False
FIG_SIZE = (3.6, 2.8)

COLOR_MAIN_LINE = "#005B96"
COLOR_THRESHOLD = "#FF5733"
COLOR_SELECTED = "#2CA02C"


with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

pair2jac = {tuple(map(int, key.split("-"))): value for key, value in data["jaccard"].items()}
all_n = sorted(int(x) for x in data["num_keywords"].keys())
s_list = [s for s in all_n if (s, s + DELTA) in pair2jac]
x = np.array(s_list)
y = np.array([pair2jac[(s, s + DELTA)] for s in s_list])


fig, ax = plt.subplots(figsize=FIG_SIZE, constrained_layout=True)

ax.plot(
    x,
    y,
    marker="o",
    linewidth=2.4,
    markersize=5.0,
    color=COLOR_MAIN_LINE,
    markeredgecolor="white",
    markeredgewidth=0.9,
    label=fr"$J(S_s, S_{{s+{DELTA}}})$",
    zorder=3,
)

ax.axhline(
    STABILITY_TH,
    linestyle="--",
    linewidth=1.8,
    color=COLOR_THRESHOLD,
    alpha=0.8,
    label=f"Stability threshold ({STABILITY_TH})",
    zorder=2,
)

ax.axvline(
    SELECTED_S,
    linestyle="-.",
    linewidth=1.8,
    color=COLOR_SELECTED,
    alpha=0.85,
    label=f"Selected $s$ = {SELECTED_S}",
    zorder=2,
)

ax.set_ylim(0.0, 1.05)
ax.set_yticks(np.linspace(0.0, 1.0, 6))
ax.set_xticks(x)
ax.set_xlabel(r"Starting Top-s", fontweight="bold")
ax.set_ylabel("Jaccard Index", fontweight="bold")

if SHOW_TITLE:
    ax.set_title(fr"Keyword-set stability: $J(S_s, S_{{s+{DELTA}}})$", pad=8)

ax.grid(True, which="major", linestyle="-", linewidth=0.7, alpha=0.35, color="#CFCFCF")
ax.tick_params(axis="both", which="major", width=0.9, length=3.5)

if HAS_SEABORN:
    sns.despine(ax=ax)

legend = ax.legend(
    loc="lower right",
    frameon=True,
    framealpha=0.95,
    handlelength=1.8,
    borderpad=0.35,
    labelspacing=0.25,
)
for line in legend.get_lines():
    line.set_linewidth(2.0)

pdf_name = FIG_DIR / f"fig_jaccard_s_vs_s_plus_{DELTA}_singlecol.pdf"
png_name = FIG_DIR / f"fig_jaccard_s_vs_s_plus_{DELTA}_singlecol.png"
fig.savefig(pdf_name, bbox_inches="tight")
fig.savefig(png_name, dpi=600, bbox_inches="tight")
print(f"Saved to {pdf_name}")
print(f"Saved to {png_name}")

plt.close(fig)