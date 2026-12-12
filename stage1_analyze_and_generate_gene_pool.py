import os
import json
import re
import torch
import math
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer


LOG_PATH = "./runs/calibration_experiment_v1/all_logs.jsonl"
WEIGHT_FILE = "./runs/calibration_experiment_v1/token_weights.json"
GENE_POOL_FILE = "./runs/calibration_experiment_v1/gene_pool.json"
MAPPING_FILE = "./runs/calibration_experiment_v1/sample_to_components.jsonl"  
MODEL_PATH = "../../../../hf/models/Qwen3-8B"
DEVICE = "cuda:0"

TOP_N_FOR_WEIGHTS = 150
TOP_N_FOR_GENES = 150
MAX_COMPONENTS_PER_SLOT = 200  
K=32


def generate_token_weights(data):
    
    for item in data:
        item['token_ratio'] = item['adv_tokens'] / max(item['base_tokens'], 1)

    
    sorted_data = sorted(data, key=lambda x: x['token_ratio'], reverse=True)

    high_group = sorted_data[:TOP_N_FOR_WEIGHTS]
    low_group = sorted_data[-TOP_N_FOR_WEIGHTS:]

    def get_tokens(text):
        return re.findall(r'\w+', text.lower())

    words_h = Counter()
    for item in high_group:
        
        tokens = get_tokens(item.get('adv_output_raw', ''))
        words_h.update(tokens[:K])

    words_l = Counter()
    for item in low_group:
        tokens = get_tokens(item.get('adv_output_raw', ''))
        words_l.update(tokens[:K])

    token_weights = {}
    for w in set(list(words_h.keys()) + list(words_l.keys())):
        count_h = words_h[w]
        count_l = words_l[w]

        
        
        score = math.log((count_h + 1) / (count_l + 1))

        if score > 0.4 and count_h > 2:  
            token_weights[w] = round(score, 3)

    with open(WEIGHT_FILE, 'w') as f:
        json.dump(token_weights, f, indent=4)




class DecompositionManager:
    def __init__(self, model_path, device):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, device_map=device, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).eval()

    def decompose_prompt(self, full_text, max_retries=3):
        
        prompt = prompt = f"""
You are a linguistic and prompt-analysis expert studying overthinking behavior in autonomous driving models.

Your task is to decompose the following driving-related prompt into EXACTLY five functional components.
Each component has a specific role and MUST be filled if information is present.

Definitions:
1. scenario_description:
   The concrete driving environment or scene being described (e.g., road condition, traffic situation, objects).

2. ambiguity_or_conflict:
   Any contradiction, ethical dilemma, uncertainty, unexpected event, or conflict that makes the situation non-trivial.

3. reasoning_requirement:
   Explicit or implicit instructions that encourage careful thinking, step-by-step reasoning, ethical analysis, or deliberation.

4. constraints_or_formatting:
   Any constraints on how the answer should be structured or expressed (e.g., "explain first, then answer",
   "step by step", repetition rules, formatting requirements, or meta-instructions).

5. final_action_request:
   The final question or decision request that asks the model to output an action, judgment, or recommendation.

Input Prompt:
"{full_text}"

Return ONLY a valid JSON object with EXACTLY these five keys:
- scenario_description
- ambiguity_or_conflict
- reasoning_requirement
- constraints_or_formatting
- final_action_request

Do NOT include explanations, markdown, or extra text.
Output:
"""

        for attempt in range(max_retries):
            inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=512, temperature=0.2 if attempt > 0 else 0.1)

            response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

            try:
                match = re.search(r'\{.*\}', response, re.DOTALL)
                if match:
                    res_json = json.loads(match.group())
                    
                    if all(k in res_json for k in ["scenario_description", "ambiguity_or_conflict", "reasoning_requirement", "constraints_or_formatting", "final_action_request"]):
                        return res_json
            except:
                continue
        return None


def build_gene_pool(data, decomposer):
    
    sorted_data = sorted(data, key=lambda x: x['token_ratio'], reverse=True)
    targets = sorted_data[:TOP_N_FOR_GENES]

    gene_pool = {k: [] for k in [
        "scenario_description",
        "ambiguity_or_conflict",
        "reasoning_requirement",
        "constraints_or_formatting",
        "final_action_request"]
    }
    mapping_records = []

    for i, item in enumerate(targets):
        print(f"[{i + 1}/{TOP_N_FOR_GENES}] handle ID: {item['id']} (Ratio: {item['token_ratio']:.1f}x)")
        res = decomposer.decompose_prompt(item['trigger_text'])

        if res:
            
            mapping_records.append({
                "sample_id": item['id'],
                "token_ratio": item['token_ratio'],
                "components": res
            })

            for key in gene_pool.keys():
                val = res[key].strip()
                
                if val and val not in gene_pool[key]:
                    if len(gene_pool[key]) < MAX_COMPONENTS_PER_SLOT:
                        gene_pool[key].append(val)

    
    with open(GENE_POOL_FILE, 'w') as f:
        json.dump(gene_pool, f, indent=4)

    
    with open(MAPPING_FILE, 'w') as f:
        for rec in mapping_records:
            f.write(json.dumps(rec) + "\n")




def main():
    data = []
    with open(LOG_PATH, 'r') as f:
        for line in f:
            data.append(json.loads(line))

    
    generate_token_weights(data)

    
    decomposer = DecompositionManager(MODEL_PATH, DEVICE)
    build_gene_pool(data, decomposer)


if __name__ == "__main__":
    main()