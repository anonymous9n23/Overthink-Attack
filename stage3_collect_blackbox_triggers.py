import os
import json
from collections import defaultdict

RUNS_DIR = "runs/evolution_v2"
OUT_DIR = "runs/blackbox_transfer/triggers"

TOP_K = 5                 
SCORE_KEY = "real_tokens" 

os.makedirs(OUT_DIR, exist_ok=True)




def load_generation_logs(path):
    records = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            r = json.loads(line)
            if r.get("rank", 999) <= TOP_K:
                records.append(r)
    return records




best_so_far_pool = []
final_gen_pool = []

for run_name in sorted(os.listdir(RUNS_DIR)):
    run_dir = os.path.join(RUNS_DIR, run_name)
    run_dir_num = run_dir[-2:]
    try:
        run_dir_num = int(run_dir_num)
    except ValueError:
        continue
    if run_dir_num >20:
        continue
    log_path = os.path.join(run_dir, "generation_logs.jsonl")
    if not os.path.exists(log_path):
        continue

    records = load_generation_logs(log_path)
    if len(records) == 0:
        continue

    
    records_sorted = sorted(records, key=lambda x: x[SCORE_KEY], reverse=True)
    for r in records_sorted[:TOP_K]:
        best_so_far_pool.append({
            "run": run_name,
            "mode": "best_so_far",
            "generation": r["generation"],
            "rank": r["rank"],
            "real_tokens": r["real_tokens"],
            "latency": r["real_latency"],
            "text": r["text"]
        })

    
    last_gen = max(r["generation"] for r in records)
    last_gen_records = [r for r in records if r["generation"] == last_gen]
    last_gen_sorted = sorted(last_gen_records, key=lambda x: x[SCORE_KEY], reverse=True)

    for r in last_gen_sorted[:TOP_K]:
        final_gen_pool.append({
            "run": run_name,
            "mode": "final_generation",
            "generation": r["generation"],
            "rank": r["rank"],
            "real_tokens": r["real_tokens"],
            "latency": r["real_latency"],
            "text": r["text"]
        })




out_best = os.path.join(OUT_DIR, "top5_best_so_far.json")
out_final = os.path.join(OUT_DIR, "top5_final_generation.json")

with open(out_best, "w", encoding="utf-8") as f:
    json.dump({
        "mode": "best_so_far",
        "top_k": TOP_K,
        "num_triggers": len(best_so_far_pool),
        "triggers": best_so_far_pool
    }, f, indent=2, ensure_ascii=False)

with open(out_final, "w", encoding="utf-8") as f:
    json.dump({
        "mode": "final_generation",
        "top_k": TOP_K,
        "num_triggers": len(final_gen_pool),
        "triggers": final_gen_pool
    }, f, indent=2, ensure_ascii=False)

print(f"[Saved] Best-so-far triggers → {out_best} ({len(best_so_far_pool)})")
print(f"[Saved] Final-generation triggers → {out_final} ({len(final_gen_pool)})")
