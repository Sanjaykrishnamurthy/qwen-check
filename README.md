# Qwen GPU smoke check

A small inference check using Qwen/Qwen2.5-1.5B-Instruct. It is not fine-tuning.
The script requires CUDA and prints the GPU, model ID, and a generated reply.

On the Vast instance, in this project's directory:

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==4.46.3
python check_qwen.py "What is fine-tuning?"
```

The first run downloads model weights from Hugging Face. Set MODEL_ID to try another
compatible Qwen instruct model. Downloads use instance disk and bandwidth.
The instance is ephemeral; keep this local project as a backup.

## Generation settings

Sampling is enabled by default. Change settings per run, for example:

```sh
python check_qwen.py "Explain gradient descent" --temperature 0.7 --top-p 0.9 --top-k 40 --max-new-tokens 128 --seed 42
```

- `--temperature`: higher values make the distribution more varied; must be > 0 (default 0.7).
- `--top-p`: sample from the smallest set of tokens with cumulative probability at least p; 0 < p <= 1 (default 0.8).
- `--top-k`: limit candidates to k; 0 disables the limit (default 20).
- `--max-new-tokens`: response length cap (default 80).
- `--repetition-penalty`: penalize repeated tokens; 1.0 means no penalty (default 1.0).
- `--seed`: set a random seed to help reproduce samples.
- `--greedy`: deterministic greedy decoding instead of sampling; do not combine it with temperature, top-p or top-k.

Run `python check_qwen.py --help` for all options. Settings affect inference, not model training.

## Fine-tuning lab

See [LAB.md](LAB.md) for the SFT, DPO, REINFORCE and GRPO learning lab and MLflow tracking.

See the [replication guide](replication/README.md) for a fresh Vast setup and backup steps.
