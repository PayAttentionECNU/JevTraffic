# <img src="assets/icon.png" alt="JevTraffic icon" width="32" height="32"> JevTraffic

Traffic signal control with **Jev-style typed decision models**: the controller asks an LLM a typed question
("which phase next?", "keep or switch?") and reads the answer probabilities from **one forward pass**, without
generating text. This is an open-source, self-hosted implementation; it does not call TypeSafe's Jev API.

<div align="center">
<img alt="JevTraffic overview" src="assets/main.png" width="100%"/>
</div>

(a) Each control step reads the intersection, adds memory context, makes a situation-aware decision and keeps or
switches the phase. (b) Short-term memory holds the last five observations; long-term memory retrieves matching local
cases from prior days, backing off from specific to broad keys. (c) An event trigger asks Jev to classify the situation;
priority vehicles override the phase, otherwise Jev chooses with blocked lanes masked. Both queries share one model.

| | Generative LLM agent ("System Two") | Jev-style agent ("System One") |
|---|---|---|
| Output | free-text reasoning, then parse an answer | probability over a closed set of options |
| Invalid output | possible | impossible by construction |
| Cost per decision | prefill + hundreds of decoded tokens | one prefill |
| Confidence | none | per option, usable for gating |

## How the decider works (`jevtraffic/decider.py`)

Following [open-alternative-jev](https://github.com/ikermoel/open-alternative-jev) ("separate" mode):

1. Render the state and one typed question with lettered options as a chat turn of Qwen2.5-Instruct.
2. Run one forward pass, keep the next-token logits of the option letters, and apply softmax.
3. Optionally average over several option orders (`permutations=k`) to remove position bias.

A `Score` question (one digit 0–9) is also supported, and mixed questions are batched in `decide_items`.
Fine-tuned adapters (LoRA) and a fitted temperature (`calib.json`) are loaded with the model.

## Experiments

| | Environment | What it adds |
|---|---|---|
| v1 | [USTBench](https://arxiv.org/abs/2505.17572) TSC task, CityFlow (Hangzhou, Jinan) | zero-shot Jev; distillation from MaxPressure, reward-weighted / DPO fine-tuning, temperature calibration, confidence gating |
| v2 | [SingleTSCBaselines](https://github.com/Traffic-Alpha/SingleTSCBaselines), SUMO, 12 real junctions | 7B Jev distilled from MaxPressure; triggered context agent; emergency-vehicle and lane-blockage plans; long-term memory with optional per-junction LoRA |
| v3 | same | [UniTSA](https://ieeexplore.ieee.org/document/10400811) as teacher and baseline; 0.5B / 1.5B keep-or-switch students |
| v4–v6 | same | universal PressLight / AttendLight / IntelliLight baselines; few-shot adaptation (1 / 10 / 50 episodes) with a validation gate; PPO on the student; DAgger |

On SUMO, France_Massy, SouthKorea_Songdo and Hongkong_YMT and the `random_perturbation` demand pattern are held out.
Checkpoints are selected on validation seed 100; test results use seeds 0–2.
Controllers can also retrieve similar past situations (`--case_mode`), see the [case memory guide](docs/分层情景记忆.md).

> USTBench maps answers with `['ETWT','ELWL','NTST','NLSL']`, while the roadnet phase order is
> `ETWT, NTST, ELWL, NLSL`, so an answer `ELWL` activates N/S through. We use the roadnet order.

## Layout

```
jevtraffic/   decider.py · env.py, agents.py, prompts.py (CityFlow) · sumo_env.py, sumo_prompts.py, sumo_agents.py (SUMO)
              memory.py, events.py, longterm.py, days.py, case_memory.py · unitsa.py, rl_baselines.py, rl_jev.py
run_tsc.py    one CityFlow episode: --agent fixedtime | random | maxqueue | maxpressure | rollout-greedy | jev | jev-score | llm-gen
run_sumo.py   one SUMO episode: --agent fixtime | webster | sotl | maxpressure | mp | jev | unitsa | presslight | attendlight | intellilight
scripts/      data collection, training, calibration, evaluation and per-version pipelines (below)
tests/        CPU-only unit tests
jev-module-study/  module ablation scripts; they import from a sibling jev-pr1-four-scenarios/ checkout that is not in this repo
```

Outputs go to `results/`, `ckpt/`, `data/`, `logs/` and `records/`, which are git-ignored.

## Setup

```bash
bash scripts/fetch_third_party.sh   # USTBench, SingleTSCBaselines and TransSimHub at pinned commits, plus the CityFlow data
bash scripts/sync.sh                # rsync to the GPU server; put REMOTE=user@host and PORT in .sync.env (git-ignored)
bash scripts/setup_server.sh        # on the server: venv over the vLLM conda env, CityFlow, SUMO, models via hf-mirror
pytest tests/                       # CPU-only
```

Long runs go through `bash scripts/screen_run.sh <name> <command...>` (log in `logs/screen/<name>.log`).

## Running

**v1, CityFlow**

```bash
bash scripts/run_baselines.sh && bash scripts/run_llm.sh          # rule baselines; zero-shot Jev and generative CoT
bash scripts/collect_all.sh                                       # MaxPressure rollouts with counterfactual costs
.venv/bin/python scripts/train_lora.py --train "data/finetune/train/*.jsonl" --out ckpt/distill-typed --loss ce
.venv/bin/python scripts/calibrate.py --adapters ckpt/distill-typed --fit "data/finetune/val/*.jsonl"
ADAPTERS=ckpt/distill-typed bash scripts/run_finetuned.sh
.venv/bin/python scripts/analyze.py                               # -> results/summary.md
```

**v2–v3, SUMO**

```bash
bash scripts/run_sumo_baselines.sh                                # FixTime / Webster / SOTL / MaxPressure
bash scripts/sumo_collect_all.sh                                  # MaxPressure data for the 7B Jev
ADAPTERS=ckpt/sumo-distill bash scripts/run_sumo_jev.sh e34       # context agent and event plans
bash scripts/run_days_all.sh                                      # simulated days with long-term memory
bash scripts/train_unitsa_all.sh                                  # UniTSA teacher
bash scripts/sumo_collect_unitsa_all.sh && bash scripts/train_unitsa_students.sh
.venv/bin/python scripts/analyze_sumo.py                          # -> results/sumo/summary.md
```

**v4–v6, baselines, RL, few-shot and DAgger**

```bash
bash scripts/v4_pipeline.sh baselines           # universal DQN baselines and their few-shot budgets
bash scripts/v4_pipeline.sh jev                 # PPO on the student
bash scripts/v5_pipeline.sh rl                  # also: rules, fewshot; Little's-law reward, checkpoint selection
.venv/bin/python scripts/fewshot_gate.py        # keep an adapted model only if it beats zero-shot on validation
bash scripts/v6_pipeline.sh                     # DAgger rounds (v6b, v6c: follow-up runs)
.venv/bin/python scripts/main_tables.py         # zero-shot and few-shot tables -> results/sumo/main_tables.md
```
