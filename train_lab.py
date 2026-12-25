"""Small arithmetic fine-tuning lab: SFT, DPO, REINFORCE and GRPO."""
import argparse
import math
import os
import random
import re
from pathlib import Path

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["sft", "dpo", "reinforce", "grpo"])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--group-size", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--max-operand", type=int, default=999)
    p.add_argument("--output", default="outputs/lab")
    a = p.parse_args()
    if a.steps < 1 or a.group_size < 2:
        p.error("steps must be positive and group size must be at least 2")
    if not math.isfinite(a.temperature) or a.temperature <= 0:
        p.error("temperature must be finite and positive")
    if not math.isfinite(a.learning_rate) or a.learning_rate <= 0:
        p.error("learning rate must be finite and positive")
    if not 9 <= a.max_operand <= 9999:
        p.error("max operand must be between 9 and 9999")
    return a

def examples(max_operand):
    # Fixed split: same held-out pairs for every run and every method.
    width = max_operand + 1
    indices = random.Random(1234).sample(range(width * width), 100)
    pairs = [divmod(index, width) for index in indices]
    return pairs[:80], pairs[80:]

def question(x, y):
    return f"What is {x} + {y}? Reply with only the integer."

def prompt(tokenizer, x, y):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question(x, y)}],
        tokenize=False, add_generation_prompt=True)

def score(completion, answer):
    value = completion.strip()
    return float(bool(re.fullmatch(r"[+-]?\d+", value)) and int(value) == answer)

def reward_func(completions, answer, **kwargs):
    return [score(c, int(a)) for c, a in zip(completions, answer)]

def evaluate(model, tokenizer, pairs):
    import torch
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in pairs:
            inputs = tokenizer(prompt(tokenizer, x, y), return_tensors="pt",
                               add_special_tokens=False).to(model.device)
            output = model.generate(**inputs, max_new_tokens=16, do_sample=False, temperature=None, top_p=None, top_k=None,
                                    pad_token_id=tokenizer.eos_token_id)
            completion = tokenizer.decode(output[0, inputs.input_ids.shape[1]:],
                                          skip_special_tokens=True)
            total += score(completion, x + y)
    return total / len(pairs)

def reinforce(model, tokenizer, pairs, args):
    """One sampled trajectory per update; zero baseline and binary reward."""
    import mlflow
    import torch
    rng = random.Random(args.seed)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate, weight_decay=0.0)
    for step in range(1, args.steps + 1):
        x, y = rng.choice(pairs)
        inputs = tokenizer(prompt(tokenizer, x, y), return_tensors="pt",
                           add_special_tokens=False).to(model.device)
        n_prompt = inputs.input_ids.shape[1]
        model.eval()
        with torch.no_grad():
            ids = model.generate(**inputs, do_sample=True, top_k=0, top_p=1.0,
                                 temperature=args.temperature, max_new_tokens=16,
                                 pad_token_id=tokenizer.eos_token_id)
        tokens = ids[:, n_prompt:]
        completion = tokenizer.decode(tokens[0], skip_special_tokens=True)
        reward = score(completion, x + y)
        model.train()
        optimizer.zero_grad()
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        logits = logits[:, n_prompt - 1:-1, :].float() / args.temperature
        logp = logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).sum()
        loss = -reward * logp
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        mlflow.log_metrics({"reward": reward, "loss": loss.item(),
                            "completion_tokens": tokens.shape[1]}, step=step)
        print(f"step={step} reward={reward} completion={completion!r}", flush=True)

def main():
    args = arguments()
    import time
    import mlflow
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer, DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run this on the GPU instance.")
    set_seed(args.seed)
    train_pairs, heldout = examples(args.max_operand)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                      target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    tracking_uri = Path("mlruns").resolve().as_uri()
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    os.environ["MLFLOW_EXPERIMENT_NAME"] = "qwen-arithmetic-lab"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("qwen-arithmetic-lab")
    with mlflow.start_run(run_name=f"{args.method}-seed{args.seed}") as run:
        output_dir = str(Path(args.output) / run.info.run_id)
        mlflow.log_params({"lab_method": args.method, "lab_model": args.model,
                           "lab_steps": args.steps, "lab_seed": args.seed,
                           "lab_temperature": args.temperature,
                           "lab_group_size": args.group_size,
                           "lab_learning_rate": args.learning_rate,
                         "lab_max_operand": args.max_operand,
                           "lab_split_seed": 1234, "lab_reward": "strict_integer"})
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        if args.method == "reinforce":
            model = get_peft_model(model, lora).to("cuda")
            before = evaluate(model, tokenizer, heldout)
            reinforce(model, tokenizer, train_pairs, args)
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
        else:
            common = dict(output_dir=output_dir, max_steps=args.steps,
                          learning_rate=args.learning_rate, logging_steps=1,
                          save_strategy="no", bf16=True, report_to=["mlflow"],
                          seed=args.seed, gradient_checkpointing=True,
                          gradient_checkpointing_kwargs={"use_reentrant": False})
            rows = [{"prompt": prompt(tokenizer, x, y), "answer": x + y}
                    for x, y in train_pairs]
            if args.method == "sft":
                data = Dataset.from_list([{"text": r["prompt"] + str(r["answer"])
                                           + tokenizer.eos_token} for r in rows])
                config = SFTConfig(**common, per_device_train_batch_size=1,
                                   max_seq_length=128, dataset_text_field="text")
                trainer = SFTTrainer(model=model, args=config, train_dataset=data,
                                     processing_class=tokenizer, peft_config=lora)
            elif args.method == "dpo":
                data = Dataset.from_list([{"prompt": r["prompt"],
                                           "chosen": str(r["answer"]),
                                           "rejected": str(r["answer"] + 1)} for r in rows])
                config = DPOConfig(**common, per_device_train_batch_size=1,
                                   max_length=128, max_prompt_length=96, beta=0.1)
                trainer = DPOTrainer(model=model, args=config, train_dataset=data,
                                     processing_class=tokenizer, peft_config=lora)
            else:
                data = Dataset.from_list(rows)
                config = GRPOConfig(**common, per_device_train_batch_size=args.group_size,
                                    num_generations=args.group_size,
                                    temperature=args.temperature, max_prompt_length=96,
                                    max_completion_length=16, beta=0.04,
                                    remove_unused_columns=False)
                trainer = GRPOTrainer(model=model, args=config, train_dataset=data,
                                      processing_class=tokenizer, peft_config=lora,
                                      reward_funcs=reward_func)
            model = trainer.model.to("cuda")
            before = evaluate(model, tokenizer, heldout)
            trainer.train()
            trainer.save_model(output_dir)
            tokenizer.save_pretrained(output_dir)
        after = evaluate(model, tokenizer, heldout)
        mlflow.log_metrics({"heldout_accuracy_before": before,
                            "heldout_accuracy_after": after,
                            "elapsed_seconds": time.monotonic() - started,
                            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30})
        print(f"held-out accuracy: {before:.3f} -> {after:.3f}; adapter: {output_dir}")

if __name__ == "__main__":
    main()
