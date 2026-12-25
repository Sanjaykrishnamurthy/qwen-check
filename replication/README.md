# Recreate the Qwen lab on a fresh Vast GPU

This guide takes you from a new instance to inference, four toy fine-tuning methods and MLflow. Commands marked **GPU** run in the SSH session on Vast; commands marked **Mac** run in a separate Terminal on your Mac. Run one command at a time and wait for it to finish.

Tested on an NVIDIA CUDA template, RTX 3090 (24 GB), 32 GB disk, Python 3.12.16, PyTorch 2.5.1+cu124 and the pinned lab packages. One-step GPU smoke checks passed for SFT, DPO, REINFORCE and GRPO. These are plumbing checks, not evidence of improvement. The model, template and transitive dependencies can change, so exact results are not guaranteed. See [LAB.md](../LAB.md) for method details and limitations.

## 1. Rent and connect

1. In Vast.ai, check your balance and choose an NVIDIA CUDA template with a CUDA-capable GPU with bfloat16 support (a 24 GB RTX 3090 worked) and at least 32 GB disk. Check the current hourly, disk and bandwidth prices before renting. Allow room for the model, packages and outputs. The original run used $0.178/hr plus storage and bandwidth; future prices may differ.
2. Set a total spending limit for yourself and monitor the balance and time. An account balance is not necessarily a hard cap. Stopping compute may leave storage charges; check Vast's current billing rules. Back up first, then destroy the instance when you are done if you want to end its storage charges too.
3. Wait until the instance is running. In Vast's Connect panel, copy the current SSH command and run it in Mac Terminal. Use the SSH key associated with your Vast account. The host and port change for each instance; do not reuse the old command. Verify any unfamiliar host key through a trusted source. Once connected, the prompt is on the GPU host.

## 2. Check the host and get the project (GPU)

```sh
nvidia-smi
python --version
git --version
df -h /workspace
```

`nvidia-smi` should show the GPU and a working driver. If Python, pip or Git is missing, use an appropriate template or install them before continuing. A driver compatible with CUDA 12.4 is required for the PyTorch wheel below. Do not continue if the GPU is unavailable.

```sh
cd /workspace
git clone https://github.com/Sanjaykrishnamurthy/qwen-check.git
cd qwen-check
git log -1 --oneline
```

The repository is public, so cloning needs no GitHub credentials. Record the commit shown with your results. The lab code tested here was commit `5783129`; newer commits may change it. If the folder already exists, inspect it rather than cloning over it.

## 3. Install dependencies (GPU)

The tested CUDA template used its existing Python environment. These commands install into that environment. First-time downloads include several GB of PyTorch/CUDA packages, plus about 3.1 GB of Qwen model weights at the first run; budget time, disk and bandwidth.

```sh
python -m pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-lab.txt
```

The requirements file pins Transformers, TRL, PEFT, Datasets, Accelerate and MLflow. Wait for successful completion of each command. Then check CUDA:

```sh
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')"
```

Expect `True` and the GPU name. If not, check `nvidia-smi`, the driver/template and the PyTorch install before running the lab.

## 4. Run inference (GPU)

From `/workspace/qwen-check`:

```sh
python check_qwen.py "What is fine-tuning?"
python check_qwen.py --help
```

The first command downloads `Qwen/Qwen2.5-1.5B-Instruct` from Hugging Face, loads it on CUDA and prints a reply. The default is sampled; use `--greedy` for deterministic decoding, or see help for temperature, top-p, top-k and seed. This is inference, not training.

## 5. Try the learning lab (GPU)

Run these one at a time from the project directory. Each is a one-step smoke test; wait for the prompt to return before starting the next. The synthetic task is addition, and the scripts save LoRA adapters, not a complete new base model.

```sh
python train_lab.py --help
python train_lab.py sft --steps 1 --seed 42
python train_lab.py dpo --steps 1 --seed 42
python train_lab.py reinforce --steps 1 --temperature 0.7 --seed 42
python train_lab.py grpo --steps 1 --group-size 4 --temperature 1.0 --seed 42
```

Each run reports held-out accuracy before and after and logs a run in `mlruns/`; adapters go under `outputs/lab/`. On the original default-range one-step checks, accuracy was 0.95 before and after, and GRPO reward standard deviation was 0. These tiny tests are not meaningful training results. If all group rewards are equal, GRPO has no relative advantage. The base model may already solve much of this toy task.

Next, read [LAB.md](../LAB.md) and try its five-step examples. Compare GRPO group size 2 vs 4 at the same temperature, then temperature 0.7 vs 1.0 at the same group size. Change one setting at a time, repeat seeds and compare reward, reward_std, held-out accuracy, elapsed time and peak GPU memory. Larger groups cost more memory and compute; equal steps are not equal compute. Increase steps only after checking cost and available memory.

After a training run, see [test a saved adapter](#8-test-a-saved-adapter) below for inference commands.

## 6. Open MLflow on your Mac

In the GPU SSH session, from `/workspace/qwen-check`, start the UI and leave it running:

```sh
mlflow ui --host 127.0.0.1 --port 5050
```

In a **second Mac Terminal**, make an SSH tunnel. Replace `PORT`, `USER` and `HOST` with the current values from Vast's Connect command (for example, the proxy SSH port and host). Do not type the placeholders literally:

```sh
ssh -N -L 8050:127.0.0.1:5050 -p PORT USER@HOST
```

Keep that terminal open and visit http://127.0.0.1:8050 in your Mac browser. Select the experiment and compare runs. The UI is bound to the GPU's loopback, not publicly exposed. If local port 8050 is occupied, choose a different local port in the tunnel and URL. Press Ctrl-C in the tunnel and UI terminals when finished.

## 7. Back up before destroying

GitHub contains the source and guide, not the ignored `mlruns/` or `outputs/` directories, model cache, uncommitted changes or credentials. Keep any results you want before destroying the instance. From the GPU project directory after runs have finished:

```sh
tar -czf /workspace/qwen-lab-backup.tar.gz mlruns outputs
ls -lh /workspace/qwen-lab-backup.tar.gz
git status --short
```

Review and preserve any changed source files separately. In a Mac Terminal, replace the connection placeholders with the current Vast SSH details:

```sh
scp -P PORT USER@HOST:/workspace/qwen-lab-backup.tar.gz ~/Downloads/
tar -tzf ~/Downloads/qwen-lab-backup.tar.gz | head
```

Confirm the transfer completed and inspect the archive before destroying. To restore on a future host, clone the repo at `/workspace/qwen-check`, copy the archive there and extract it with `tar -xzf qwen-lab-backup.tar.gz` from that directory. Do not overwrite runs you want to keep. MLflow file-store metadata can contain absolute artifact paths; restoring to a different path can break artifact links. Model weights are not in this archive and may need downloading again.

After verifying backups, use Vast's controls to stop or destroy the instance according to your needs and verify the final billing state. Destruction is permanent. The old instance's repo-scoped deploy key is not needed to clone this public repo; if retiring that instance, revoke the unused key in GitHub repo Settings > Deploy keys. Never put private keys or tokens in the repository.

## Troubleshooting

- CUDA unavailable: check `nvidia-smi`, the instance driver and `torch.cuda.is_available()`; redo setup on a compatible GPU template.
- Out of memory: close other GPU processes, reduce GRPO group size or choose a larger GPU. Monitor with `nvidia-smi`.
- Download or disk errors: check free space, network and balance. The first model and package downloads are large.
- MLflow page unavailable: keep both the UI and tunnel running; check ports, host, username, SSH port and project directory. Run the UI from the directory containing `mlruns/`.
- For options and objective details, see `python train_lab.py --help`, [LAB.md](../LAB.md) and the root [README](../README.md).

## 8. Test a saved adapter

After a lab training run, use the same CUDA environment and project directory. The run prints its adapter directory; you can also list saved adapter configs:

```sh
cd /workspace/qwen-check
find outputs -name adapter_config.json -print
```

Set `ADAPTER` to the **parent directory** of the intended config, replacing the example run ID with your own. Adapters and `mlruns/` are ignored by Git and are not included in the GitHub clone; train a run or restore your backup first.

```sh
ADAPTER=outputs/lab/REPLACE_WITH_RUN_ID
python eval_arithmetic.py --adapter "$ADAPTER"
```

On the original Vast instance, if the one-step GRPO smoke output still exists, this exact path can be used instead:

```sh
ADAPTER=outputs/smoke-grpo4/b4077dd720fc468ebc0461846d76815b
python eval_arithmetic.py --adapter "$ADAPTER"
```

The default compares the base model and adapter on 20 fresh addition pairs (operands 0–999, seed 2026) using the same prompt and greedy decoding. It prints expected, base and adapter answers, then strict exact-integer accuracy. The fresh pairs exclude the lab train and held-out pairs and their reversals. Base-model pretraining overlap is unknown.

Try a chosen pair, or change the count and seed and save the output:

```sh
python eval_arithmetic.py --adapter "$ADAPTER" --pair 569 430
python eval_arithmetic.py --adapter "$ADAPTER" --count 50 --seed 2027 --max-operand 999 | tee addition-test.txt
python eval_arithmetic.py --help
```

A chosen pair may overlap the lab split. For fresh-pair exclusion, `--max-operand` must match the training run's setting (default 999). The script loads the base model named in the adapter config and the saved tokenizer; it may download missing base weights. It does not log inference to MLflow. Back up any output you want to keep.

In the original one-step GRPO smoke check, both base and adapter scored 17/20 on the default fresh pairs, with identical answers. This small test does not demonstrate a training improvement or general arithmetic ability; results can vary with environment and adapter.
