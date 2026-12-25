import argparse
import math
import os

parser = argparse.ArgumentParser(description="Run a Qwen GPU inference check.")
parser.add_argument("prompt", nargs="*", help="Prompt text (quote it or use multiple words)")
parser.add_argument("--temperature", type=float, help="Sampling temperature (> 0; default: 0.7)")
parser.add_argument("--top-p", type=float, help="Nucleus probability (0 < p <= 1; default: 0.8)")
parser.add_argument("--top-k", type=int, help="Top-k candidates (>= 0; 0 disables; default: 20)")
parser.add_argument("--max-new-tokens", type=int, default=80, help="Maximum generated tokens (default: 80)")
parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty (> 0; default: 1.0)")
parser.add_argument("--seed", type=int, help="Random seed for repeatable sampling")
parser.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of sampling")
args = parser.parse_args()

if args.greedy and any(v is not None for v in (args.temperature, args.top_p, args.top_k)):
    parser.error("--greedy cannot be combined with sampling parameters")
temperature = 0.7 if args.temperature is None else args.temperature
top_p = 0.8 if args.top_p is None else args.top_p
top_k = 20 if args.top_k is None else args.top_k
if not math.isfinite(temperature) or temperature <= 0:
    parser.error("--temperature must be finite and greater than 0")
if not math.isfinite(top_p) or not 0 < top_p <= 1:
    parser.error("--top-p must be finite and in (0, 1]")
if top_k < 0:
    parser.error("--top-k must be at least 0")
if args.max_new_tokens < 1:
    parser.error("--max-new-tokens must be at least 1")
if not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0:
    parser.error("--repetition-penalty must be finite and greater than 0")
if args.seed is not None and not 0 <= args.seed <= 2**63 - 1:
    parser.error("--seed must be between 0 and 2^63 - 1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
prompt = " ".join(args.prompt) or "Explain fine-tuning in one sentence."
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available; run this on the GPU instance.")
if args.seed is not None:
    torch.manual_seed(args.seed)

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Model: {model_id}")
if args.greedy:
    print(f"Decoding: greedy, max_new_tokens={args.max_new_tokens}, repetition_penalty={args.repetition_penalty}")
else:
    print(f"Sampling: temperature={temperature}, top_p={top_p}, top_k={top_k}, max_new_tokens={args.max_new_tokens}, repetition_penalty={args.repetition_penalty}, seed={args.seed}")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda")
model.eval()
chat = [{"role": "user", "content": prompt}]
formatted = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(formatted, return_tensors="pt").to("cuda")
generation = dict(max_new_tokens=args.max_new_tokens, repetition_penalty=args.repetition_penalty)
if args.greedy:
    generation.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=50)
else:
    generation.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
with torch.inference_mode():
    output = model.generate(**inputs, **generation)
reply = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(reply, skip_special_tokens=True))
