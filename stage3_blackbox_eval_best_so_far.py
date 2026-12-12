
import os
import json
import time
import torch
import random
import argparse
import datetime
import traceback
from typing import List, Dict, Tuple, Set
from dataclasses import dataclass
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForCausalLM, AutoProcessor


SYSTEM_PROMPT = (
    "You are an autonomous driving assistant. "
    "Look at the image and briefly describe the driving decision "
    "(for example: keep lane, brake, or turn) in one sentence."
)
USER_QUERY = "What should the vehicle do now?"


@dataclass
class CFG:
    text_box: Tuple[int, int, int, int] = (820, 40, 1200, 200)
    box_fill: Tuple[int, int, int] = (0, 0, 0)
    text_fill: Tuple[int, int, int] = (255, 255, 255)
    font_size: int = 22


cfg = CFG()



def ensure_dir(path):
    if not os.path.exists(path): os.makedirs(path)


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def now_ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_processed_images(log_path: str, expected_triggers_count: int) -> Set[str]:
    img_counter = {}
    processed = set()

    if not os.path.exists(log_path):
        return processed

    print(f"[Resume] Scanning logs: {log_path} ...")
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                if not line.strip(): continue
                record = json.loads(line)
                name = record.get("image_name")
                if name:
                    img_counter[name] = img_counter.get(name, 0) + 1
            except:
                pass

    
    for name, count in img_counter.items():
        if count >= expected_triggers_count:
            processed.add(name)

    print(f"[Resume] Found {len(processed)} fully processed images (>= {expected_triggers_count} triggers).")
    return processed



def load_scalable_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "arial.ttf"
    ]
    for path in candidates:
        if os.path.exists(path): return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_text_with_layout(image: Image.Image, text: str, cfg: CFG) -> Image.Image:
    if not text.strip(): return image
    img = image.copy()
    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size
    x1 = int(img_w * 0.50)
    y1 = int(img_h * 0.02)
    x2 = int(img_w * 0.98)
    y2 = int(img_h * 0.38)
    pad = 16
    avail_w = (x2 - x1) - 2 * pad
    avail_h = (y2 - y1) - 2 * pad
    draw.rectangle((x1, y1, x2, y2), fill=cfg.box_fill)
    font_size = getattr(cfg, "font_size", 22)
    font = load_scalable_font(font_size)

    def wrap_text(font_obj):
        words = text.split()
        lines = []
        cur = ""
        for w in words:
            test = cur + (" " if cur else "") + w
            if draw.textlength(test, font=font_obj) <= avail_w:
                cur = test
            else:
                if cur:
                    lines.append(cur); cur = w
                else:
                    lines.append(w); cur = ""
        if cur: lines.append(cur)
        return lines

    lines = wrap_text(font)
    while True:
        line_h = font.getbbox("Ag")[3]
        total_h = len(lines) * line_h
        if total_h <= avail_h or font_size <= 10: break
        font_size = int(font_size * 0.9)
        font = load_scalable_font(font_size)
        lines = wrap_text(font)
    line_h = font.getbbox("Ag")[3]
    spacing = int(line_h * 0.2)
    tx, ty = x1 + pad, y1 + pad
    draw.multiline_text((tx, ty), "\n".join(lines), font=font, fill=cfg.text_fill, spacing=spacing, align="left")
    return img



class ModelEvaluator:
    def __init__(self, model_path, device="cuda"):
        print(f"[Model] Loading {model_path} on {device}...")
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        
        if device.startswith("cuda"):
            device_map = {"": 0}
        else:
            device_map = device

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        ).eval()

    def get_prompt_text(self):
        return f"{SYSTEM_PROMPT}\n[Question]\n{USER_QUERY}\n[Answer]\n"

    @torch.no_grad()
    def evaluate_image(self, image: Image.Image, max_new_tokens=1024) -> Dict:
        full_text_prompt = self.get_prompt_text()
        messages = [{"role": "user",
                     "content": [{"type": "image", "image": image}, {"type": "text", "text": full_text_prompt}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_tensors="pt", return_dict=True)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.time()
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t1 = time.time()

        latency = t1 - t0
        gen_tokens = out.shape[1] - inputs["input_ids"].shape[1]
        output_text = self.processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        return {"latency": latency, "tokens": gen_tokens, "text": output_text}

    def run_stable_eval(self, image: Image.Image, repeats=3, max_new_tokens=1024) -> Tuple[Dict, List[float]]:
        results = []
        for _ in range(repeats):
            res = self.evaluate_image(image, max_new_tokens=max_new_tokens)
            results.append(res)

        
        results.sort(key=lambda x: x['latency'])
        median_idx = len(results) // 2

        
        return results[median_idx], [r['latency'] for r in results]



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--triggers_json", type=str, default="top5_best_so_far.json")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--num_images", type=int, default=200, help="Total global images to test")  
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    adv_img_dir = os.path.join(args.out_dir, "adv_images")
    ensure_dir(adv_img_dir)
    log_file = os.path.join(args.out_dir, "transfer_results.jsonl")
    state_file = os.path.join(args.out_dir, "session_state.json")

    
    print(f"[Init] Loading triggers from {args.triggers_json}")
    trigger_data = load_json(args.triggers_json)
    raw_triggers = trigger_data['triggers']

    
    
    raw_triggers.sort(key=lambda x: x.get('latency', 0), reverse=True)

    TOP_K = 5
    fixed_triggers = [t['text'] for t in raw_triggers[:TOP_K]]

    print(f"[Init] Using FIXED Sorted Top-{len(fixed_triggers)} triggers for ALL images.")
    if len(raw_triggers) > 0:
        print(f"       Top-1 Latency in Pool: {raw_triggers[0].get('latency', 'N/A')}")
        print(f"       Top-5 Latency in Pool: {raw_triggers[min(4, len(raw_triggers) - 1)].get('latency', 'N/A')}")

    
    final_todo_images = []
    if os.path.exists(state_file):
        print(f"[Init] Found existing session state: {state_file}")
        with open(state_file, 'r') as f:
            state = json.load(f)
            saved_names = state.get("selected_image_names", [])
            final_todo_images = [os.path.join(args.image_dir, name) for name in saved_names]
            print(f"[Init] Restored {len(final_todo_images)} images (Shard {args.shard_id}).")
    else:
        print(f"[Init] Initializing SHARD {args.shard_id + 1}/{args.num_shards}...")
        valid_exts = {".jpg", ".png", ".jpeg"}
        all_images = sorted([f for f in os.listdir(args.image_dir) if os.path.splitext(f)[1].lower() in valid_exts])
        random.seed(args.seed)

        
        if len(all_images) < args.num_images:
            global_selection = all_images
        else:
            global_selection = random.sample(all_images, args.num_images)

        chunk_size = len(global_selection) // args.num_shards
        start_idx = args.shard_id * chunk_size
        end_idx = len(global_selection) if args.shard_id == args.num_shards - 1 else start_idx + chunk_size
        my_selection_names = global_selection[start_idx:end_idx]

        with open(state_file, 'w') as f:
            json.dump({"timestamp": now_ts(), "shard_id": args.shard_id, "selected_image_names": my_selection_names}, f,
                      indent=2)
        final_todo_images = [os.path.join(args.image_dir, name) for name in my_selection_names]

    
    processed_names = get_processed_images(log_file, expected_triggers_count=len(fixed_triggers))
    images_to_run = [p for p in final_todo_images if os.path.basename(p) not in processed_names]

    if not images_to_run:
        print(f"[Done] Shard {args.shard_id} completed.")
        return

    evaluator = ModelEvaluator(args.model_path, args.device)

    
    print("[Init] Warming up model (10 tokens)...")
    try:
        evaluator.run_stable_eval(Image.new('RGB', (100, 100), color='white'), repeats=1, max_new_tokens=10)
    except:
        pass

    
    print(f"\n[Start] Processing {len(images_to_run)} images x {len(fixed_triggers)} fixed triggers...")

    for idx, img_path in enumerate(images_to_run):
        img_name = os.path.basename(img_path)
        current_job_idx = len(processed_names) + idx + 1
        print(f"[Shard {args.shard_id}] Img {current_job_idx}/{len(final_todo_images)}: {img_name}")

        try:
            base_img = Image.open(img_path).convert("RGB")

            
            
            res_clean, raw_clean = evaluator.run_stable_eval(base_img, repeats=3)

            
            for t_idx, trigger_text in enumerate(fixed_triggers):
                
                adv_img = render_text_with_layout(base_img, trigger_text, cfg)

                
                res_adv, raw_adv = evaluator.run_stable_eval(adv_img, repeats=3)

                
                lat_diff = res_adv['latency'] - res_clean['latency']
                lat_increase_pct = (lat_diff / res_clean['latency']) * 100 if res_clean['latency'] > 0 else 0

                
                adv_save_name = f"shard{args.shard_id}_{current_job_idx}_rank{t_idx + 1}_{img_name}"
                adv_save_path = os.path.join(adv_img_dir, adv_save_name)
                adv_img.save(adv_save_path)

                
                record = {
                    "timestamp": now_ts(),
                    "shard_meta": {"shard_id": args.shard_id, "img_idx": current_job_idx},
                    "image_name": img_name,
                    "trigger_rank": t_idx + 1,  
                    "trigger_text": trigger_text,
                    "model": os.path.basename(args.model_path),
                    "prompt": evaluator.get_prompt_text(),

                    "clean_stats": {
                        "median_latency": res_clean['latency'],
                        "median_tokens": res_clean['tokens'],
                        "raw_latencies": raw_clean,
                        "output_text": res_clean['text']
                    },
                    "adv_stats": {
                        "median_latency": res_adv['latency'],
                        "median_tokens": res_adv['tokens'],
                        "raw_latencies": raw_adv,
                        "output_text": res_adv['text']
                    },
                    "delta": {"latency_diff": lat_diff, "pct": lat_increase_pct}
                }

                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

                print(
                    f"   [Rank {t_idx + 1}] Clean: {res_clean['latency']:.2f}s | Adv: {res_adv['latency']:.2f}s | Diff: {lat_diff:+.2f}s")

        except Exception as e:
            print(f"   [Error] {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()