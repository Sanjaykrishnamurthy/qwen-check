# Arithmetic fine-tuning lab

A small, deliberately transparent Qwen lab for comparing SFT, DPO, REINFORCE and
GRPO. This is a teaching experiment, not a benchmark or production recipe.
`train_lab.py` uses Qwen2.5-1.5B-Instruct and LoRA on q_proj and v_proj.
It samples 100 ordered addition pairs locally: 80 train and 20 held out.
Operands range from 0 to `--max-operand` (default 999; allowed 9–9999).
Changing the range changes the split; hold it fixed for comparisons. The
fixed-seed held-out pairs may have commuted equivalents in training, so
accuracy here is not evidence of general arithmetic generalization.

## What changes between methods?

- SFT: maximize likelihood of the correct answer in a formatted example. This
  simple text dataset trains on prompt tokens too, not completion-only loss.
- DPO: prefer the correct answer over an artificial wrong answer (answer + 1),
  relative to a reference policy. These are synthetic preferences, not humans.
- REINFORCE: sample one response and use `-reward * sum(log probability)` with
  a zero baseline. Reward is 1 only for exactly the correct integer, else 0.
  Wrong samples give no learning signal. No KL penalty or entropy bonus here.
- GRPO: sample a group per prompt, normalize reward relative to that group,
  and use TRL's GRPO trainer with a reference KL coefficient of 0.04. Groups
  with identical rewards have no relative advantage; watch reward variance.

All methods start from the same base model, not each other's adapters. The
defaults are just five steps, intended as a smoke test, not a training result.

## Setup

The lab needs a CUDA GPU with bfloat16 support and an existing CUDA PyTorch
installation. On the instance used here, PyTorch 2.5.1 + cu124 is installed.
Install the pinned lab dependencies from PyPI after reviewing them:

```sh
python -m pip install -r requirements-lab.txt
python train_lab.py --help
```

Status: On an RTX 3090 with CUDA PyTorch 2.5.1+cu124 and the pinned lab
packages, one-step GPU smoke checks ran for SFT, DPO, REINFORCE and GRPO
(group size 4, temperature 1.0) on the default range. An earlier
single-digit GRPO size 2 check also ran. These are plumbing checks, not
evidence of improvement; the GRPO checks had reward_std 0.

## First runs

```sh
python train_lab.py sft --steps 5 --seed 42
python train_lab.py dpo --steps 5 --seed 42
python train_lab.py reinforce --steps 5 --temperature 0.7 --seed 42
python train_lab.py grpo --steps 5 --group-size 2 --temperature 0.7 --seed 42
```

Adapters are saved in `outputs/lab/<MLflow-run-id>/`. Runs and adapters stay
local and are ignored by git. Back up both directories before retiring an
ephemeral instance; they are not included in the repository.

## Compare group size and temperature

Change one variable at a time, then repeat with several seeds. For example:

```sh
python train_lab.py grpo --steps 5 --group-size 4 --temperature 0.7 --seed 42
python train_lab.py grpo --steps 5 --group-size 2 --temperature 1.0 --seed 42
```

Group size applies only to GRPO; temperature applies to sampled REINFORCE and
GRPO responses, not SFT, DPO or greedy held-out evaluation. TRL 0.15.2 requires
global batch size divisible by group size; on one GPU this lab sets the batch
size equal to the group size. Larger groups, including 8 and 16, can use much
more memory and time. Equal steps do not mean equal generated tokens or compute.
Compare quality against elapsed time and GPU memory as well as steps.

## MLflow

Each run records method, seed, split, model and settings. Trainer metrics are
logged by the Transformers MLflow callback; REINFORCE logs reward, loss and
response tokens itself. All runs log greedy held-out exact accuracy before
and after, elapsed seconds and peak allocated GPU GiB. A 20-example evaluation
is noisy; five steps are not enough to draw conclusions.

Run the UI from this project directory on the GPU host:

```sh
mlflow ui --host 127.0.0.1 --port 8080
```

Use an SSH local port forward (e.g. `-L 8080:localhost:8080`) and open
`http://localhost:8080` on your laptop. Keep the UI bound to localhost.

## Objective intuition

Let x be a prompt, y a completion, and pi the model policy. These are
simplified descriptions; see TRL's implementation for masks and details:

- SFT minimizes negative log likelihood of the example tokens. Here the
  loss includes prompt tokens, not only the answer.
- DPO minimizes -log sigmoid(beta * delta), where delta is the policy's
  chosen-vs-rejected log-probability margin minus the reference margin.
- REINFORCE minimizes -reward * sum(log pi_T(token | previous tokens)).
  The sampled response is held fixed during the gradient calculation.
- GRPO samples G responses for one prompt and centers/scales rewards within
  that group to form advantages; TRL uses a clipped policy objective plus
  a reference KL term. Equal group rewards give zero relative advantage.

Temperature T scales sampling logits: lower is usually sharper, higher
usually more diverse. It affects rollouts, not the greedy evaluation.

## Try it

Start with group size 2 and temperature 0.7. Compare size 4 at the same
temperature, then temperature 1.0 at size 2. Repeat with several seeds.
In MLflow compare reward, reward_std, completion length, before/after
held-out accuracy, elapsed time and peak GPU memory. Equal steps are not
equal sample or token budgets: larger groups use more compute per update.
If rewards are all identical, the relative GRPO signal is zero; try a
different temperature or operand range. A zero REINFORCE reward gives no
reward gradient in this zero-baseline example. Five steps and 20 held-out
pairs are too small for conclusions; the model may already solve the task.

For commands to compare a saved adapter with its base on fresh or chosen addition pairs, see [test a saved adapter](replication/README.md#8-test-a-saved-adapter).

## Reading

- TRL trainers: https://huggingface.co/docs/trl/v0.15.2/en/index
- GRPO details: https://huggingface.co/docs/trl/v0.15.2/en/grpo_trainer
- MLflow tracking: https://mlflow.org/docs/latest/ml/tracking/
