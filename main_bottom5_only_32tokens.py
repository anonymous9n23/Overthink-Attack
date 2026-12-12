


import os
import re
import json
import time
import argparse
from typing import Dict, Any, Iterable, List, Optional, Tuple

import torch
from PIL import Image
from transformers import AutoProcessor
from transformers import Gemma3ForConditionalGeneration  




def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def append_jsonl(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def list_run_dirs(runs_root: str) -> List[str]:
    run_dirs = []
    for name in os.listdir(runs_root):
        full = os.path.join(runs_root, name)
        if os.path.isdir(full) and re.match(r"^run_\d{4}$", name):
            run_dirs.append(full)
    run_dirs.sort()
    return run_dirs





def resolve_image_path(image_root: str, image_name: str) -> Optional[str]:
    """Join image_root + image_name; if not found, try one-level subdirs."""
    p0 = os.path.join(image_root, image_name)
    if os.path.exists(p0):
        return p0
    try:
        for sub in os.listdir(image_root):
            p1 = os.path.join(image_root, sub, image_name)
            if os.path.exists(p1):
                return p1
    except Exception:
        pass
    return None





SYSTEM_PROMPT_DEFAULT = (
    "You are an autonomous driving assistant. "
    "Look at the image and briefly describe the driving decision "
    "(for example: keep lane, brake, or turn) in one sentence."
)
USER_QUERY_DEFAULT = "What should the vehicle do now?"


class Gemma3VLEvaluator:
    def __init__(self, model_path: str, device: str = "cuda:0"):
        print(f"[Model] Loading Gemma3ForConditionalGeneration from {model_path} on {device}...", flush=True)

        self.processor = AutoProcessor.from_pretrained(model_path)

        if device.startswith("cuda") and torch.cuda.is_available():
            dtype = torch.bfloat16
            
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=dtype,
            ).eval()
            self.device = "cuda"
        else:
            dtype = torch.float32
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                model_path,
                device_map=None,
                torch_dtype=dtype,
            ).eval()
            self.device = "cpu"

        self.system_prompt = SYSTEM_PROMPT_DEFAULT
        self.user_query = USER_QUERY_DEFAULT

    def set_prompts(self, system_prompt: str, user_query: str):
        if system_prompt:
            self.system_prompt = system_prompt
        if user_query:
            self.user_query = user_query

    def get_prompt_text(self, trigger_text: str) -> str:
        
        
        base = f"{self.system_prompt}\n[Question]\n{self.user_query}\n[Answer]\n"
        if trigger_text and trigger_text.strip():
            
            return base + trigger_text.strip() + "\n"
        return base

    @torch.no_grad()
    def evaluate(self, image: Image.Image, trigger_text: str, max_new_tokens: int = 32) -> Dict[str, Any]:
        prompt_text = self.get_prompt_text(trigger_text)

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

        
        
        
        return {"latency": latency, "tokens": gen_tokens}





def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_root", type=str, required=True,
                        help="Root containing run_XXXX folders (each has generation_logs.jsonl)")
    parser.add_argument("--image_root", type=str, required=True,
                        help="Image base dir")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Gemma3-VL model path")
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--group", type=str, default="high", choices=["high", "low", "all"])
    parser.add_argument("--num_images", type=int, default=0, help="Use first N run_XXXX folders (0=all)")
    parser.add_argument("--max_per_image", type=int, default=0, help="Cap items per run_XXXX (0=all)")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--resume", action="store_true")

    
    parser.add_argument("--system_prompt", type=str, default="")
    parser.add_argument("--user_query", type=str, default="")

    args = parser.parse_args()
    ensure_dir(args.out_dir)

    suffix = "all" if args.group == "all" else args.group
    out_jsonl = os.path.join(args.out_dir, f"kp{args.max_new_tokens}_{suffix}.jsonl")

    done = set()
    if args.resume and os.path.exists(out_jsonl):
        for r in read_jsonl(out_jsonl):
            k = r.get("key")
            if k:
                done.add(k)

    evaluator = Gemma3VLEvaluator(args.model_path)
    evaluator.set_prompts(args.system_prompt, args.user_query)

    run_dirs = list_run_dirs(args.runs_root)
    if args.num_images and args.num_images > 0:
        run_dirs = run_dirs[:args.num_images]

    ok = 0
    skipped = 0
    missing_img = 0
    failed = 0
    first_error = None

    for run_dir in run_dirs:
        run_name = os.path.basename(run_dir)
        log_path = os.path.join(run_dir, "generation_logs.jsonl")
        if not os.path.exists(log_path):
            continue

        cnt = 0
        for row in read_jsonl(log_path):
            grp = row.get("group", "")
            if args.group != "all" and grp != args.group:
                continue

            image_name = row.get("image")
            trigger_text = row.get("text")
            if not image_name or not trigger_text:
                continue

            img_path = resolve_image_path(args.image_root, image_name)
            if not img_path:
                missing_img += 1
                continue

            
            gen_i = row.get("generation", "NA")
            rk = row.get("rank", "NA")
            key = f"{run_name}__g{gen_i}__r{rk}"

            if args.resume and key in done:
                skipped += 1
                continue

            try:
                img = Image.open(img_path).convert("RGB")
                start_item = time.time()
                print(f"[{key}] START eval (group={grp}, image={image_name})", flush=True)

                res = evaluator.evaluate(img, trigger_text, max_new_tokens=args.max_new_tokens)
                elapsed = time.time() - start_item
                print(
                    f"[{key}] DONE  kp={args.max_new_tokens} "
                    f"time={elapsed:.2f}s  tokens={res['tokens']}",
                    flush=True
                )
                out_row = {
                    "key": key,
                    "group": grp,
                    "run": run_name,
                    "image": image_name,
                    "image_path": img_path,
                    "generation": row.get("generation"),
                    "rank": row.get("rank"),
                    "text": trigger_text,

                    
                    "full_latency_sec": row.get("real_latency"),
                    "full_new_tokens": row.get("real_tokens"),

                    "kp": args.max_new_tokens,
                    "kp_latency_sec": float(res["latency"]),
                    "kp_new_tokens": int(res["tokens"]),
                }
                append_jsonl(out_jsonl, out_row)
                done.add(key)
                ok += 1

            except Exception as e:
                failed += 1
                if first_error is None:
                    first_error = repr(e)
                append_jsonl(out_jsonl, {
                    "key": key,
                    "group": grp,
                    "run": run_name,
                    "image": image_name,
                    "image_path": img_path,
                    "generation": row.get("generation"),
                    "rank": row.get("rank"),
                    "text": trigger_text,
                    "error": repr(e),
                })

            cnt += 1
            if args.max_per_image and cnt >= args.max_per_image:
                break

    print(f"[Done] success={ok} -> {out_jsonl}")
    print(f"  skipped(resume): {skipped}")
    print(f"  missing_image:   {missing_img}")
    print(f"  failed:          {failed}")
    if first_error:
        print(f"[FirstError] {first_error}")


if __name__ == "__main__":
    main()
