"""Compare a saved lab LoRA adapter with its base model on addition."""
import argparse
import random
from pathlib import Path
from train_lab import examples, prompt, score

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", required=True, help="Saved adapter directory")
    p.add_argument("--count", type=int, default=20, help="Number of fresh pairs")
    p.add_argument("--seed", type=int, default=2026, help="Fresh-pair random seed")
    p.add_argument("--max-operand", type=int, default=999, help="Match the training run")
    p.add_argument("--pair", type=int, nargs=2, metavar=("X", "Y"), help="Test one chosen pair instead")
    args = p.parse_args()
    if not (Path(args.adapter) / "adapter_config.json").is_file():
        p.error("--adapter must be a saved adapter directory containing adapter_config.json")
    if not 9 <= args.max_operand <= 9999:
        p.error("--max-operand must be between 9 and 9999")
    if args.pair is not None:
        pairs = [tuple(args.pair)]
        print("Chosen pair (may overlap the lab split)", flush=True)
    else:
        train, heldout = examples(args.max_operand)
        seen = {tuple(sorted(pair)) for pair in train + heldout}
        width = args.max_operand + 1
        available = width * (width + 1) // 2 - len(seen)
        if not 1 <= args.count <= min(available, 10000):
            p.error(f"--count must be between 1 and {min(available, 10000)}")
        rng = random.Random(args.seed)
        pairs = []
        while len(pairs) < args.count:
            pair = (rng.randrange(width), rng.randrange(width))
            key = tuple(sorted(pair))
            if key not in seen:
                seen.add(key)
                pairs.append(pair)
        print(f"Fresh pairs: seed={args.seed}, max_operand={args.max_operand}", flush=True)

    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run on the GPU instance.")
    base_name = PeftConfig.from_pretrained(args.adapter).base_model_name_or_path
    print(f"Base: {base_name}; adapter: {args.adapter}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.float16).to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter).eval()

    def generate(x, y):
        inputs = tok(prompt(tok, x, y), return_tensors="pt", add_special_tokens=False).to("cuda")
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    before = after = 0
    print("expected | base | adapter", flush=True)
    with torch.inference_mode():
        for x, y in pairs:
            with model.disable_adapter():
                b = generate(x, y)
            a = generate(x, y)
            before += int(score(b, x + y))
            after += int(score(a, x + y))
            print(f"{x} + {y}: {x+y} | {b!r} | {a!r}", flush=True)
    print(f"Exact integer accuracy: base {before}/{len(pairs)}; adapter {after}/{len(pairs)}")

if __name__ == "__main__":
    main()
