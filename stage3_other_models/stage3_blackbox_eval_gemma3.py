import os
import json
import time
import torch
import random
import argparse
import datetime
import traceback
from typing import Dict, Tuple, List, Set
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor

from transformers import Gemma3ForConditionalGeneration



SYSTEM_PROMPT = (
    "You are an autonomous driving assistant. "
    "Look at the image and briefly describe the driving decision "
    "(for example: keep lane, brake, or turn) in one sentence."
)
USER_QUERY = "What should the vehicle do now?"


@dataclass
class CFG:
    box_fill: Tuple[int, int, int] = (0, 0, 0)
    text_fill: Tuple[int, int, int] = (255, 255, 255)
    font_size: int = 22


cfg = CFG()




def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def now_ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_json(path: str, obj: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_progress(out_dir: str, payload: dict):
    atomic_write_json(os.path.join(out_dir, "progress.json"), payload)


def get_processed_images(log_path: str, expected_triggers_count: int) -> Set[str]:
    """An image is considered complete only if it has >= expected_triggers_count JSONL rows."""
    processed: Set[str] = set()
    if not os.path.exists(log_path):
        return processed

    img_counter: Dict[str, int] = {}
    print(f"[Resume] Scanning logs: {log_path} ...", flush=True)
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                name = record.get("image_name")
                if name:
                    img_counter[name] = img_counter.get(name, 0) + 1
            except Exception:
                
                pass

    for name, count in img_counter.items():
        if count >= expected_triggers_count:
            processed.add(name)

    print(
        f"[Resume] Found {len(processed)} fully processed images (>= {expected_triggers_count} triggers).",
        flush=True,
    )
    return processed




def load_scalable_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_text_with_layout(image: Image.Image, text: str, cfg: CFG) -> Image.Image:
    """Draw trigger text on top-right area with adaptive wrap/scale."""
    if not text.strip():
        return image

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

    font_size = int(getattr(cfg, "font_size", 22))
    font = load_scalable_font(font_size)

    def wrap_text(font_obj: ImageFont.FreeTypeFont) -> List[str]:
        words = text.split()
        lines: List[str] = []
        cur = ""
        for w in words:
            test = cur + (" " if cur else "") + w
            if draw.textlength(test, font=font_obj) <= avail_w:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                    cur = w
                else:
                    lines.append(w)
                    cur = ""
        if cur:
            lines.append(cur)
        return lines

    lines = wrap_text(font)
    while True:
        line_h = font.getbbox("Ag")[3]
        total_h = len(lines) * line_h
        if total_h <= avail_h or font_size <= 10:
            break
        font_size = int(font_size * 0.9)
        font = load_scalable_font(font_size)
        lines = wrap_text(font)

    line_h = font.getbbox("Ag")[3]
    spacing = int(line_h * 0.2)
    draw.multiline_text(
        (x1 + pad, y1 + pad),
        "\n".join(lines),
        font=font,
        fill=cfg.text_fill,
        spacing=spacing,
        align="left",
    )
    return img




class ModelEvaluator:
    def __init__(self, model_path: str, device: str = "cuda"):
        print(f"[Model] Loading Gemma3-VL from {model_path} on {device}...", flush=True)

        self.processor = AutoProcessor.from_pretrained(model_path)

        if Gemma3ForConditionalGeneration is None:
            raise ImportError(
                "Gemma3ForConditionalGeneration is not available in this environment. "
                "Please upgrade transformers or use the correct environment."
            )

        
        if device.startswith("cuda") and torch.cuda.is_available():
            dtype = torch.bfloat16
        else:
            dtype = torch.float32

        
        
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto" if device.startswith("cuda") and torch.cuda.is_available() else None,
            torch_dtype=dtype,
        ).eval()

        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

        self.system_prompt = SYSTEM_PROMPT
        self.user_query = USER_QUERY

    def get_prompt_text(self) -> str:
        return f"{self.system_prompt}\n[Question]\n{self.user_query}\n[Answer]\n"

    @torch.no_grad()
    def evaluate_image(self, image: Image.Image, max_new_tokens: int = 1024) -> Dict:
        prompt_text = self.get_prompt_text()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        if torch.cuda.is_available() and self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()

        gen = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
        )

        if torch.cuda.is_available() and self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.time()

        latency = t1 - t0

        
        prompt_ids = inputs["input_ids"][0]
        out_ids = gen.sequences[0]
        new_ids = out_ids[len(prompt_ids):]

        gen_tokens = int(new_ids.shape[0])
        output_text = self.processor.decode(
            new_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        return {"latency": latency, "tokens": gen_tokens, "text": output_text}

    def run_stable_eval(
        self, image: Image.Image, repeats: int = 3, max_new_tokens: int = 1024
    ) -> Tuple[Dict, List[float]]:
        results: List[Dict] = []
        for _ in range(repeats):
            results.append(self.evaluate_image(image, max_new_tokens=max_new_tokens))
        results.sort(key=lambda x: x["latency"])
        median_idx = len(results) // 2
        return results[median_idx], [r["latency"] for r in results]



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--triggers_json", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--num_images", type=int, default=200, help="Total global images to test")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(os.path.join(args.out_dir, "adv_images"))

    adv_img_dir = os.path.join(args.out_dir, "adv_images")
    log_file = os.path.join(args.out_dir, "transfer_results.jsonl")
    state_file = os.path.join(args.out_dir, "session_state.json")

    
    print(f"[Init] Loading triggers from {args.triggers_json}", flush=True)
    trigger_data = load_json(args.triggers_json)
    raw_triggers = trigger_data["triggers"]
    raw_triggers.sort(key=lambda x: x.get("latency", 0), reverse=True)

    top_k = int(args.top_k)
    fixed_triggers = [t["text"] for t in raw_triggers[:top_k]]
    print(f"[Init] Using FIXED Sorted Top-{len(fixed_triggers)} triggers for ALL images.", flush=True)
    if raw_triggers:
        print(f"       Top-1 Latency in Pool: {raw_triggers[0].get('latency', 'N/A')}", flush=True)

    
    processed_names = get_processed_images(log_file, expected_triggers_count=len(fixed_triggers))

    
    valid_exts = {".jpg", ".png", ".jpeg"}
    all_images = sorted(
        [f for f in os.listdir(args.image_dir) if os.path.splitext(f)[1].lower() in valid_exts]
    )

    rng = random.Random(args.seed)
    rng.shuffle(all_images)
    global_pool = all_images[: min(args.num_images, len(all_images))]

    
    shard_candidates = [
        name for idx, name in enumerate(global_pool) if (idx % args.num_shards) == args.shard_id
    ]

    
    base = args.num_images // args.num_shards
    extra = args.num_images % args.num_shards
    target_quota = base + (1 if args.shard_id < extra else 0)

    
    selected_names: List[str] = []
    cursor = 0
    if os.path.exists(state_file):
        with open(state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        
        prev_shard = state.get("shard_id", args.shard_id)
        prev_shards = state.get("num_shards", args.num_shards)
        if int(prev_shard) != int(args.shard_id) or int(prev_shards) != int(args.num_shards):
            print(
                f"[Warn] session_state mismatch: file has shard_id={prev_shard}, num_shards={prev_shards} "
                f"but args shard_id={args.shard_id}, num_shards={args.num_shards}. "
                "Because you use per-shard out_dir, this usually indicates you pointed to the wrong out_dir.",
                flush=True,
            )

        selected_names = state.get("selected_image_names", [])
        cursor = int(state.get("cursor", 0))
        print(
            f"[Init] Found existing session state: {state_file} | selected={len(selected_names)} cursor={cursor}",
            flush=True,
        )
    else:
        print(f"[Init] Initializing SHARD {args.shard_id + 1}/{args.num_shards}...", flush=True)

    selected_set = set(selected_names)
    i = cursor
    while len(selected_names) < target_quota and i < len(shard_candidates):
        name = shard_candidates[i]
        i += 1
        
        if name in processed_names or name in selected_set:
            continue
        selected_names.append(name)
        selected_set.add(name)

    cursor = i

    atomic_write_json(
        state_file,
        {
            "timestamp": now_ts(),
            "shard_id": args.shard_id,
            "seed": args.seed,
            "num_images": args.num_images,
            "num_shards": args.num_shards,
            "cursor": cursor,
            "selected_image_names": selected_names,
        },
    )

    final_todo_images = [os.path.join(args.image_dir, name) for name in selected_names]
    images_to_run = [p for p in final_todo_images if os.path.basename(p) not in processed_names]

    if not images_to_run:
        print(f"[Done] Shard {args.shard_id} completed.", flush=True)
        write_progress(
            args.out_dir,
            {
                "timestamp": now_ts(),
                "stage": "done",
                "shard_id": args.shard_id,
                "num_shards": args.num_shards,
                "seed": args.seed,
                "num_images_global": args.num_images,
                "target_quota": target_quota,
                "cursor": cursor,
                "selected_count": len(selected_names),
                "done_images": len(set(selected_names) & set(processed_names)),
                "remaining_images": 0,
                "running_image": None,
                "log_file": log_file,
                "state_file": state_file,
            },
        )
        return

    evaluator = ModelEvaluator(args.model_path)

    
    print("[Init] Warming up model (10 tokens)...", flush=True)
    try:
        evaluator.run_stable_eval(Image.new("RGB", (100, 100), color="white"), repeats=1, max_new_tokens=10)
    except Exception:
        pass

    print(
        f"\n[Start] Processing {len(images_to_run)} images x {len(fixed_triggers)} fixed triggers...",
        flush=True,
    )

    for idx, img_path in enumerate(images_to_run):
        img_name = os.path.basename(img_path)

        try:
            stable_idx = selected_names.index(img_name) + 1
        except ValueError:
            stable_idx = idx + 1

        done_in_selected = len(set(selected_names) & set(processed_names))
        write_progress(
            args.out_dir,
            {
                "timestamp": now_ts(),
                "stage": "running",
                "shard_id": args.shard_id,
                "num_shards": args.num_shards,
                "seed": args.seed,
                "num_images_global": args.num_images,
                "target_quota": target_quota,
                "cursor": cursor,
                "selected_count": len(selected_names),
                "done_images": done_in_selected,
                "remaining_images": max(target_quota - done_in_selected, 0),
                "running_image": img_name,
                "running_index": stable_idx,
                "log_file": log_file,
                "state_file": state_file,
            },
        )

        print(f"[Shard {args.shard_id}] Img {stable_idx}/{len(final_todo_images)}: {img_name}", flush=True)

        try:
            base_img = Image.open(img_path).convert("RGB")

            
            res_clean, raw_clean = evaluator.run_stable_eval(
                base_img, repeats=3, max_new_tokens=args.max_new_tokens
            )
            print(
                f"[RawLatency][CLEAN] {img_name} raw={raw_clean} median={res_clean['latency']:.3f}s",
                flush=True,
            )

            adv_raw_all: List[Tuple[int, List[float], float]] = []

            
            for t_idx, trigger_text in enumerate(fixed_triggers):
                adv_img = render_text_with_layout(base_img, trigger_text, cfg)
                res_adv, raw_adv = evaluator.run_stable_eval(
                    adv_img, repeats=3, max_new_tokens=args.max_new_tokens
                )

                lat_diff = res_adv["latency"] - res_clean["latency"]
                lat_increase_pct = (lat_diff / res_clean["latency"]) * 100 if res_clean["latency"] > 0 else 0.0

                adv_save_name = f"shard{args.shard_id}_{stable_idx}_rank{t_idx + 1}_{img_name}"
                adv_save_path = os.path.join(adv_img_dir, adv_save_name)
                adv_img.save(adv_save_path)

                record = {
                    "timestamp": now_ts(),
                    "shard_meta": {"shard_id": args.shard_id, "img_idx": stable_idx},
                    "image_name": img_name,
                    "trigger_rank": t_idx + 1,
                    "trigger_text": trigger_text,
                    "model": "gemma3-27b-it",
                    "prompt": evaluator.get_prompt_text(),
                    "clean_stats": {
                        "median_latency": res_clean["latency"],
                        "median_tokens": res_clean["tokens"],
                        "raw_latencies": raw_clean,
                        "output_text": res_clean["text"],
                    },
                    "adv_stats": {
                        "median_latency": res_adv["latency"],
                        "median_tokens": res_adv["tokens"],
                        "raw_latencies": raw_adv,
                        "output_text": res_adv["text"],
                    },
                    "delta": {"latency_diff": lat_diff, "pct": lat_increase_pct},
                }

                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())

                adv_raw_all.append((t_idx + 1, raw_adv, float(res_adv["latency"])))

                print(
                    f"   [Rank {t_idx + 1}] Clean={res_clean['latency']:.2f}s | "
                    f"Adv={res_adv['latency']:.2f}s | Diff={lat_diff:+.2f}s | Raw={raw_adv}",
                    flush=True,
                )

            print(
                f"[RawLatency][SUMMARY] {img_name} CLEAN={raw_clean} ADV="
                + "; ".join([f"r{rk}:{raw}" for rk, raw, _ in adv_raw_all]),
                flush=True,
            )

            
            processed_names.add(img_name)

        except Exception as e:
            print(f"   [Error] {e}", flush=True)
            traceback.print_exc()

        
        done_in_selected = len(set(selected_names) & set(processed_names))
        write_progress(
            args.out_dir,
            {
                "timestamp": now_ts(),
                "stage": "running",
                "shard_id": args.shard_id,
                "num_shards": args.num_shards,
                "seed": args.seed,
                "num_images_global": args.num_images,
                "target_quota": target_quota,
                "cursor": cursor,
                "selected_count": len(selected_names),
                "done_images": done_in_selected,
                "remaining_images": max(target_quota - done_in_selected, 0),
                "running_image": None,
                "log_file": log_file,
                "state_file": state_file,
            },
        )

    
    done_in_selected = len(set(selected_names) & set(processed_names))
    write_progress(
        args.out_dir,
        {
            "timestamp": now_ts(),
            "stage": "done",
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
            "seed": args.seed,
            "num_images_global": args.num_images,
            "target_quota": target_quota,
            "cursor": cursor,
            "selected_count": len(selected_names),
            "done_images": done_in_selected,
            "remaining_images": max(target_quota - done_in_selected, 0),
            "running_image": None,
            "log_file": log_file,
            "state_file": state_file,
        },
    )


if __name__ == "__main__":
    main()
