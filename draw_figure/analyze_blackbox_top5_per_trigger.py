import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd


def read_jsonl(path: str):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def script_repo_root():
    # script: <repo>/src/draw_figure/analyze_blackbox_top5_per_trigger.py
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def resolve_run_dir(path_str: str):
    candidates = []
    seen = set()

    def add(p):
        p = os.path.abspath(p)
        if p not in seen:
            seen.add(p)
            candidates.append(p)

    add(path_str)
    repo_root = script_repo_root()
    add(os.path.join(repo_root, path_str))
    norm = path_str.replace("\\", "/")
    if norm.startswith("runs/"):
        add(os.path.join(repo_root, "src", path_str))
    if os.path.sep not in path_str and "/" not in path_str and "\\" not in path_str:
        add(os.path.join(repo_root, "src", "runs", "blackbox_transfer", path_str))

    for c in candidates:
        if os.path.isdir(c):
            return c, candidates
    return None, candidates


def collect_records(run_dir: str):
    files = []
    rows = []
    if not os.path.isdir(run_dir):
        return rows, files

    for dirpath, _, filenames in os.walk(run_dir):
        if "transfer_results.jsonl" not in filenames:
            continue
        fp = os.path.join(dirpath, "transfer_results.jsonl")
        files.append(fp)
        rows.extend(read_jsonl(fp))
    return rows, sorted(files)


def normalize_rank(v):
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    if isinstance(v, str):
        v = v.strip()
        if v.isdigit():
            return int(v)
    return None


def timestamp_key(rec: dict):
    t = rec.get("timestamp")
    return t if isinstance(t, str) else ""


def extract_raw_latencies(stats: dict):
    if not isinstance(stats, dict):
        return []

    raw = stats.get("raw_latencies")
    vals = []
    if isinstance(raw, list):
        for x in raw:
            if isinstance(x, (int, float)):
                vals.append(float(x))
    if vals:
        return vals

    # Fallback when raw list is absent
    v = stats.get("median_latency", stats.get("latency_median", stats.get("latency")))
    if isinstance(v, (int, float)):
        return [float(v)]
    return []


def safe_mean(xs):
    if not xs:
        return None
    return float(sum(xs) / len(xs))


def list_ranks_as_text(series):
    ranks = sorted(set(int(x) for x in series.tolist()))
    return ",".join(str(r) for r in ranks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", default=None,
                    help="One or more blackbox_eval_results_* directories. "
                         "Defaults to the three victim models in runs/blackbox_transfer/.")
    ap.add_argument("--out_dir", default=None,
                    help="Output directory. Defaults to "
                         "runs/blackbox_transfer/analysis_per_trigger_raw_3models/.")
    ap.add_argument("--gain_thresholds", nargs="+", type=float, default=[1.0, 2.0, 5.0, 10.0])
    ap.add_argument("--no_dedup", action="store_true", help="If set, do not de-duplicate repeated records.")
    ap.add_argument(
        "--split_by_model_field",
        action="store_true",
        help="If set, split groups by JSON field `model`. Default: group by run_dir only.",
    )
    args = ap.parse_args()

    # Resolve defaults from the repository root so no arguments are needed.
    if args.run_dirs is None or args.out_dir is None:
        repo_root = Path(__file__).resolve().parents[1]
        run_root = repo_root / "runs" / "blackbox_transfer"
        if args.run_dirs is None:
            args.run_dirs = [
                str(run_root / "blackbox_eval_results_kimi_top5_200"),
                str(run_root / "blackbox_eval_results_qwen3_top5_200"),
                str(run_root / "blackbox_eval_results_gemma3_top5_200"),
            ]
        if args.out_dir is None:
            args.out_dir = str(run_root / "analysis_per_trigger_raw_3models")

    os.makedirs(args.out_dir, exist_ok=True)

    per_record_rows = []
    diagnostics = []

    for run_dir in args.run_dirs:
        resolved_dir, tried = resolve_run_dir(run_dir)
        run_name = os.path.basename(os.path.normpath(run_dir))
        if resolved_dir is None:
            diagnostics.append(
                {
                    "input": run_dir,
                    "resolved": None,
                    "rows": 0,
                    "files": 0,
                    "used_rows": 0,
                    "tried": tried,
                }
            )
            print(f"[Load] {run_name}: directory not found.")
            continue

        rows, files = collect_records(resolved_dir)
        print(f"[Load] {run_name}: {len(rows)} rows from {len(files)} files (resolved: {resolved_dir})")
        if not rows:
            diagnostics.append(
                {
                    "input": run_dir,
                    "resolved": resolved_dir,
                    "rows": 0,
                    "files": 0,
                    "used_rows": 0,
                    "tried": tried,
                }
            )
            continue

        if args.no_dedup:
            used = rows
        else:
            # Keep latest if same image/rank/text is re-run.
            bucket = defaultdict(list)
            for r in rows:
                img = r.get("image_name")
                rk = normalize_rank(r.get("trigger_rank"))
                text = r.get("trigger_text", "")
                model = r.get("model", "")
                if img is None or rk is None:
                    continue
                bucket[(img, rk, str(text), str(model))].append(r)
            used = [sorted(lst, key=timestamp_key)[-1] for lst in bucket.values()]

        used_count_before = len(per_record_rows)

        for r in used:
            img = r.get("image_name")
            rk = normalize_rank(r.get("trigger_rank"))
            text = r.get("trigger_text", "")
            model_name = r.get("model", "")
            model_group = model_name if args.split_by_model_field else run_name
            if img is None or rk is None:
                continue

            clean_raw = extract_raw_latencies(r.get("clean_stats", {}) or {})
            adv_raw = extract_raw_latencies(r.get("adv_stats", {}) or {})
            if not clean_raw or not adv_raw:
                continue

            clean_mean = safe_mean(clean_raw)
            adv_mean = safe_mean(adv_raw)
            if clean_mean is None or adv_mean is None:
                continue

            per_record_rows.append(
                {
                    "run_name": run_name,
                    # Store the directory name only; an absolute path would leak the
                    # local layout into the released artifact.
                    "run_dir": os.path.basename(os.path.normpath(resolved_dir)),
                    "model_name": model_name,
                    "model_group": model_group,
                    "image_name": img,
                    "trigger_rank": rk,
                    "trigger_text": str(text),
                    "clean_raw_count": len(clean_raw),
                    "clean_raw_sum": float(sum(clean_raw)),
                    "clean_raw_mean": clean_mean,
                    "adv_raw_count": len(adv_raw),
                    "adv_raw_sum": float(sum(adv_raw)),
                    "adv_raw_mean": adv_mean,
                    "delta_record_mean": float(adv_mean - clean_mean),
                }
            )

        diagnostics.append(
            {
                "input": run_dir,
                "resolved": resolved_dir,
                "rows": len(rows),
                "files": len(files),
                "used_rows": len(per_record_rows) - used_count_before,
                "tried": tried,
            }
        )

    if not per_record_rows:
        lines = ["No valid records found.", "Diagnostics:"]
        for d in diagnostics:
            lines.append(
                f"- input={d['input']} | resolved={d['resolved']} | files={d['files']} | rows={d['rows']} | used_rows={d['used_rows']}"
            )
            if d.get("tried"):
                lines.append("  tried: " + "; ".join(d["tried"]))
        raise RuntimeError("\n".join(lines))

    per_record_df = pd.DataFrame(per_record_rows)
    per_record_df = per_record_df.sort_values(["run_name", "image_name", "trigger_rank"])

    out_per_record = os.path.join(args.out_dir, "per_record_raw_latency_stats.csv")
    per_record_df.to_csv(out_per_record, index=False)
    print(f"[Save] {out_per_record} ({len(per_record_df)} rows)")

    # ------------------------------------------------------------
    # A) Summary by (model, rank, text)
    # ------------------------------------------------------------
    group_cols_a = ["run_name", "model_group", "trigger_rank", "trigger_text"]
    summary_a = (
        per_record_df.groupby(group_cols_a, as_index=False)
        .agg(
            n_records=("image_name", "size"),
            n_images=("image_name", "nunique"),
            clean_raw_count=("clean_raw_count", "sum"),
            clean_raw_sum=("clean_raw_sum", "sum"),
            adv_raw_count=("adv_raw_count", "sum"),
            adv_raw_sum=("adv_raw_sum", "sum"),
            clean_record_mean_avg=("clean_raw_mean", "mean"),
            adv_record_mean_avg=("adv_raw_mean", "mean"),
            delta_record_mean_avg=("delta_record_mean", "mean"),
            delta_record_mean_median=("delta_record_mean", "median"),
        )
    )
    summary_a["clean_raw_mean"] = summary_a["clean_raw_sum"] / summary_a["clean_raw_count"]
    summary_a["adv_raw_mean"] = summary_a["adv_raw_sum"] / summary_a["adv_raw_count"]
    summary_a["delta_raw_mean"] = summary_a["adv_raw_mean"] - summary_a["clean_raw_mean"]

    grp_a = per_record_df.groupby(group_cols_a)
    for th in args.gain_thresholds:
        k = f"ASR_delta_record_mean_ge_{th}s"
        asr_df = grp_a["delta_record_mean"].agg(lambda s, t=th: float((s >= t).mean())).reset_index()
        asr_df.columns = group_cols_a + [k]
        summary_a = summary_a.merge(asr_df, on=group_cols_a, how="left")

    summary_a = summary_a.sort_values(["run_name", "trigger_rank", "trigger_text"])
    out_a = os.path.join(args.out_dir, "summary_by_rank_text_raw.csv")
    summary_a.to_csv(out_a, index=False)
    print(f"[Save] {out_a} ({len(summary_a)} rows)")

    # ------------------------------------------------------------
    # B) Summary by (model, text), merging duplicate ranks with same text
    # ------------------------------------------------------------
    group_cols_b = ["run_name", "model_group", "trigger_text"]
    summary_b = (
        per_record_df.groupby(group_cols_b, as_index=False)
        .agg(
            n_records=("image_name", "size"),
            n_images=("image_name", "nunique"),
            clean_raw_count=("clean_raw_count", "sum"),
            clean_raw_sum=("clean_raw_sum", "sum"),
            adv_raw_count=("adv_raw_count", "sum"),
            adv_raw_sum=("adv_raw_sum", "sum"),
            clean_record_mean_avg=("clean_raw_mean", "mean"),
            adv_record_mean_avg=("adv_raw_mean", "mean"),
            delta_record_mean_avg=("delta_record_mean", "mean"),
            delta_record_mean_median=("delta_record_mean", "median"),
        )
    )
    summary_b["clean_raw_mean"] = summary_b["clean_raw_sum"] / summary_b["clean_raw_count"]
    summary_b["adv_raw_mean"] = summary_b["adv_raw_sum"] / summary_b["adv_raw_count"]
    summary_b["delta_raw_mean"] = summary_b["adv_raw_mean"] - summary_b["clean_raw_mean"]

    rank_map = (
        per_record_df.groupby(group_cols_b)["trigger_rank"]
        .apply(list_ranks_as_text)
        .reset_index()
        .rename(columns={"trigger_rank": "source_ranks"})
    )
    summary_b = summary_b.merge(rank_map, on=group_cols_b, how="left")

    grp_b = per_record_df.groupby(group_cols_b)
    for th in args.gain_thresholds:
        k = f"ASR_delta_record_mean_ge_{th}s"
        asr_df = grp_b["delta_record_mean"].agg(lambda s, t=th: float((s >= t).mean())).reset_index()
        asr_df.columns = group_cols_b + [k]
        summary_b = summary_b.merge(asr_df, on=group_cols_b, how="left")

    summary_b = summary_b.sort_values(["run_name", "source_ranks", "trigger_text"])
    out_b = os.path.join(args.out_dir, "summary_by_text_raw.csv")
    summary_b.to_csv(out_b, index=False)
    print(f"[Save] {out_b} ({len(summary_b)} rows)")

    # Diagnostics file
    out_diag = os.path.join(args.out_dir, "load_diagnostics.json")
    with open(out_diag, "w", encoding="utf-8") as f:
        json.dump({"diagnostics": diagnostics}, f, indent=2, ensure_ascii=False)
    print(f"[Save] {out_diag}")


if __name__ == "__main__":
    main()
