import os
import glob
import json
from datetime import datetime


RUN_DIRS = [
    "../runs/blackbox_transfer/blackbox_eval_results_kimi_top5_200",
    "../runs/blackbox_transfer/blackbox_eval_results_qwen3_top5_200",
    "../runs/blackbox_transfer/blackbox_eval_results_gemma3_top5_200",
]


TS_FMT_CANDIDATES = [
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
]

def parse_ts(s: str):
    if not s:
        return None
    s = s.strip()
    for fmt in TS_FMT_CANDIDATES:
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            pass
    return None

def iter_jsonl_files(run_dir: str):
    
    eval_dirs = sorted(
        d for d in glob.glob(os.path.join(run_dir, "eval_*"))
        if os.path.isdir(d)
    )
    files = []
    for d in eval_dirs:
        fp = os.path.join(d, "transfer_results.jsonl")
        if os.path.isfile(fp):
            files.append(fp)
    
    if not files:
        files = sorted(glob.glob(os.path.join(run_dir, "**", "transfer_results.jsonl"), recursive=True))
    return files

def sum_latencies_from_rec(stats: dict):
    if not stats:
        return 0.0, 0
    raw = stats.get("raw_latencies", None)
    if isinstance(raw, list) and raw:
        vals = []
        for x in raw:
            if isinstance(x, (int, float)) and x >= 0:
                vals.append(float(x))
        return (sum(vals), len(vals)) if vals else (0.0, 0)

    
    med = stats.get("median_latency", stats.get("latency_median", stats.get("latency")))
    if isinstance(med, (int, float)) and med >= 0:
        return float(med), 1
    return 0.0, 0

def hhmmss(seconds: float):
    seconds = float(seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"

def analyze_one_run(run_dir: str):
    files = iter_jsonl_files(run_dir)
    total_clean_s = 0.0
    total_adv_s = 0.0
    total_calls = 0
    n_records = 0
    duplicate_records = 0
    seen_clean_images = set()
    seen_adv_pairs = set()
    unique_trigger_texts = set()

    ts_min = None
    ts_max = None

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue

                n_records += 1

                image_name = rec.get("image_name")
                trigger_text = rec.get("trigger_text")
                if not image_name or not trigger_text:
                    continue

                cs = rec.get("clean_stats", {}) or {}
                aS = rec.get("adv_stats", {}) or {}

                if image_name not in seen_clean_images:
                    s1, c1 = sum_latencies_from_rec(cs)
                    total_clean_s += s1
                    total_calls += c1
                    seen_clean_images.add(image_name)

                adv_key = (image_name, trigger_text)
                if adv_key in seen_adv_pairs:
                    duplicate_records += 1
                    continue

                s2, c2 = sum_latencies_from_rec(aS)
                total_adv_s += s2
                total_calls += c2
                seen_adv_pairs.add(adv_key)
                unique_trigger_texts.add(trigger_text)

                
                t = parse_ts(rec.get("timestamp", ""))
                if t is not None:
                    ts_min = t if ts_min is None else min(ts_min, t)
                    ts_max = t if ts_max is None else max(ts_max, t)

    infer_total = total_clean_s + total_adv_s
    wall_span = (ts_max - ts_min).total_seconds() if (ts_min and ts_max) else None

    return {
        "run_dir": run_dir,
        "n_jsonl_files": len(files),
        "n_records": n_records,
        "n_unique_images": len(seen_clean_images),
        "n_unique_triggers": len(unique_trigger_texts),
        "n_unique_adv_records": len(seen_adv_pairs),
        "n_duplicate_records": duplicate_records,
        "n_latency_calls": total_calls,
        "clean_seconds_sum": total_clean_s,
        "adv_seconds_sum": total_adv_s,
        "infer_seconds_sum": infer_total,
        "wall_seconds_span": wall_span,
        "ts_min": ts_min,
        "ts_max": ts_max,
    }

def main():
    rows = []
    for d in RUN_DIRS:
        r = analyze_one_run(d)
        rows.append(r)

    
    print("=" * 90)
    print("Per-run summary (clean counted once per image; adversarial records deduplicated by image and trigger text)")
    print("=" * 90)

    grand_clean = grand_adv = grand_total = 0.0
    for r in rows:
        grand_clean += r["clean_seconds_sum"]
        grand_adv += r["adv_seconds_sum"]
        grand_total += r["infer_seconds_sum"]

        print(f"\n[Run] {r['run_dir']}")
        print(f"  jsonl files       : {r['n_jsonl_files']}")
        print(f"  raw records       : {r['n_records']}")
        print(f"  unique images     : {r['n_unique_images']}")
        print(f"  unique triggers   : {r['n_unique_triggers']}")
        print(f"  unique adv records: {r['n_unique_adv_records']}")
        print(f"  duplicate records : {r['n_duplicate_records']}")
        print(f"  latency calls     : {r['n_latency_calls']} (deduplicated clean+adv raw latencies)")
        print(f"  clean time sum    : {hhmmss(r['clean_seconds_sum'])}")
        print(f"  adv time sum      : {hhmmss(r['adv_seconds_sum'])}")
        print(f"  infer time total  : {hhmmss(r['infer_seconds_sum'])}")

        if r["wall_seconds_span"] is not None:
            print(f"  wall-clock span   : {hhmmss(r['wall_seconds_span'])}  ({r['ts_min']}  ->  {r['ts_max']})")
        else:
            print("  wall-clock span   : N/A (timestamp parse failed or missing)")

    print("\n" + "=" * 90)
    print(f"[Grand Total] ({len(rows)} official model runs)")
    print(f"  clean sum : {hhmmss(grand_clean)}")
    print(f"  adv sum   : {hhmmss(grand_adv)}")
    print(f"  total     : {hhmmss(grand_total)}")
    print("=" * 90)

if __name__ == "__main__":
    main()
