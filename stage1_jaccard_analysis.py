import json
import re
import math
from collections import Counter
from itertools import combinations

LOG_PATH = "./runs/calibration_experiment_v1/all_logs.jsonl"
OUT_JSON  = "./runs/calibration_experiment_v1/topN_sensitivity.json"

TOP_N_CANDIDATES = [50, 75, 100, 150, 200, 250, 300, 350, 400, 450, 500]

K = 32
MIN_LOG_SCORE = 0.4
MIN_COUNT_H = 2

def tokenize(text):
    return re.findall(r'\w+', text.lower())

def load_data():
    data = []
    with open(LOG_PATH, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            item = json.loads(line)
            item["token_ratio"] = item["adv_tokens"] / max(item["base_tokens"], 1)
            data.append(item)
    return sorted(data, key=lambda x: x["token_ratio"], reverse=True)

def extract_keywords(sorted_data, N):
    high = sorted_data[:N]
    low  = sorted_data[-N:]

    ch = Counter()
    cl = Counter()

    for item in high:
        ch.update(tokenize(item["adv_output_raw"])[:K])
    for item in low:
        cl.update(tokenize(item["adv_output_raw"])[:K])

    keywords = {}
    for w in set(ch) | set(cl):
        h = ch[w]
        l = cl[w]
        score = math.log((h + 1) / (l + 1))
        if score > MIN_LOG_SCORE and h > MIN_COUNT_H:
            keywords[w] = score
    return keywords

def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)

def main():
    data = load_data()

    result = {
        "config": {
            "TOP_N_CANDIDATES": TOP_N_CANDIDATES,
            "K": K,
            "MIN_LOG_SCORE": MIN_LOG_SCORE,
            "MIN_COUNT_H": MIN_COUNT_H,
        },
        "num_keywords": {},
        "jaccard": {},
        "adjacent_jaccard": {}
    }

    keyword_sets = {}

    for N in TOP_N_CANDIDATES:
        kw = extract_keywords(data, N)
        keyword_sets[N] = set(kw.keys())
        result["num_keywords"][str(N)] = len(keyword_sets[N])
        print(f"TOP_N={N:3d} | #keywords = {len(keyword_sets[N])}")

    for n1, n2 in combinations(TOP_N_CANDIDATES, 2):
        j = jaccard(keyword_sets[n1], keyword_sets[n2])
        result["jaccard"][f"{n1}-{n2}"] = round(j, 4)

    for i in range(len(TOP_N_CANDIDATES) - 1):
        n1 = TOP_N_CANDIDATES[i]
        n2 = TOP_N_CANDIDATES[i + 1]
        j = jaccard(keyword_sets[n1], keyword_sets[n2])
        result["adjacent_jaccard"][f"{n1}-{n2}"] = round(j, 4)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nSaved sensitivity results to: {OUT_JSON}")

if __name__ == "__main__":
    main()
