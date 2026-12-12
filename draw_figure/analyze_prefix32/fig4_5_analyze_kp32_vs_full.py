import json, os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42



plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.titlesize": 10,
})

LABEL_FULL = "Full"
LABEL_PREFIX = "Prefix-32"          
LABEL_PREFIX_ZOOM = "Prefix-32 (zoom in)"

Y_LABEL = "Inference latency (s)"   


def read_jsonl(p):
    rows=[]
    with open(p,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def to_df(high_path, low_path):
    dh = pd.DataFrame(read_jsonl(high_path))
    dl = pd.DataFrame(read_jsonl(low_path))
    dh["group"]="high"
    dl["group"]="low"
    df = pd.concat([dh, dl], ignore_index=True)

    for c in ["full_latency_sec","kp_latency_sec"]:
        if c in df.columns:
            df[c]=pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["full_latency_sec","kp_latency_sec"]).copy()
    return df




def fig_high_with_prefix_inset(df, out_pdf,
                               inset_loc="upper right",
                               inset_w="48%", inset_h="48%",
                               pad_ratio=0.25,
                               min_pad=0.05):

    d = df[df.group=="high"].copy()
    full = d["full_latency_sec"].values
    pref = d["kp_latency_sec"].values  

    
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.2), constrained_layout=True)

    ax.boxplot([full, pref], tick_labels=[LABEL_FULL, LABEL_PREFIX], showfliers=False)
    ax.set_ylabel(Y_LABEL)
    ax.set_ylim(0, float(np.max(full)) * 1.05)
    ax.set_xlim(0.5, 2.5)

    
    axins = inset_axes(ax, width=inset_w, height=inset_h, loc=inset_loc, borderpad=1.0)
    axins.boxplot([pref], tick_labels=[LABEL_PREFIX_ZOOM], showfliers=False)

    pmin = float(np.min(pref))
    pmax = float(np.max(pref))
    pad = max(min_pad, (pmax - pmin) * pad_ratio)
    axins.set_ylim(pmin - pad, pmax + pad)

    axins.set_xlim(0.5, 1.5)
    axins.tick_params(axis='both', labelsize=9)

    
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)




def fig_low_plain(df, out_pdf, y0=0.0, y1=6.0):
    d = df[df.group=="low"].copy()
    full = d["full_latency_sec"].values
    pref = d["kp_latency_sec"].values

    fig, ax = plt.subplots(1, 1, figsize=(4.2, 3.2), constrained_layout=True)
    ax.boxplot([full, pref], tick_labels=[LABEL_FULL, LABEL_PREFIX], showfliers=False)
    ax.set_ylabel(Y_LABEL)
    ax.set_ylim(y0, y1)

    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    # Paths are resolved from the repository root, so the script runs from anywhere.
    repo_root = Path(__file__).resolve().parents[2]
    data_dir = repo_root / "runs" / "evolution_v2_with_bottom5_kp32"
    high = str(data_dir / "kp32_high.jsonl")
    low = str(data_dir / "kp32_low.jsonl")
    outdir = Path(__file__).resolve().parent / "32tokens_vs_full_latency_figs"
    os.makedirs(outdir, exist_ok=True)

    df = to_df(high, low)

    fig_high_with_prefix_inset(
        df, os.path.join(outdir, "latency_high.pdf"),
        inset_loc="upper right",
        inset_w="48%", inset_h="48%",
        pad_ratio=0.25
    )

    fig_low_plain(df, os.path.join(outdir, "latency_low.pdf"), y0=0.0, y1=6.0)

    print("Saved to:", outdir)
