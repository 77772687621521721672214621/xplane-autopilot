# User Manual

## 0. What has and has not been verified

This release was prepared in an environment **without PyTorch, a GPU or network access**.  To still execute the
physics and environment code, a small numpy stand-in for the *array* part of torch was used for testing only (it is not
part of the project).  Everything that needs real autograd (`nn`, `optim`) could not be run.

| Part | Status |
|---|---|
| Compilation of every file | done |
| Supervisor safety, live-parameter validation, metric aggregation, checkpoint metadata, dashboard feed, process manager | **executed, passing** (no torch needed) |
| Aircraft physics: trim, flight modes, control polarity, settling; reset modes; observation; reward terms | **executed, passing** with the numpy stand-in (`python -m autopilot.sim.physics_report`) |
| TUI (all 7 tabs, editing, live commands, kill/quit dialogs) | driven in a pseudo-terminal, works |
| Squashed-Gaussian policy, PPO update, trainer, checkpoint resume, **rollback**, evaluation | tests are written (`tests/test_pipeline.py`) but **never executed** — they are *skipped*, not faked, without torch |
| P100 compatibility | **static only**: checked against PyTorch's official release notice; never run on a GPU |
| Any training run | **not started**; nothing here shows the aircraft learns to fly |

Run `python -m autopilot test` on your machine first: with real torch the previously skipped tests run.
If something fails, the traceback shows where.

---|---|
| Python syntax of every file | compiled successfully |
| Config / run-control / formatting logic (`tests/test_ui_logic.py`) | executed, passing |
| Terminal UI (rendering, tabs, editing, live commands, quit dialog) | driven in a pseudo-terminal with fake run data; works |
| Launching a trainer from the UI and detecting a crashed trainer | executed (it correctly reported the missing `torch`) |
| **Physics, environment, policy, PPO, evaluation** | **never executed** — no torch available |
| **Any training run** | **not started** |

So the first thing you do on your machine is run the tests (section 3).  If something fails, the
traceback tells exactly where; send it back and it gets fixed.  Do not trust training results
before `python -m autopilot test` passes and the physics self-test (section 3) looks sane.

---

## 1. What this is

A single goal-conditioned policy.  Its observation contains the aircraft state **and** the goals:
target altitude, target airspeed, target heading, plus a 0/1 flag per goal ("don't care" goals are
masked out).  Because the goals are inputs, one set of weights serves every combination, e.g.
"hold 2000 ft", "climb 100 m and turn right 90°", "slow down 6 m/s and hold heading".

Curriculum (stages are mixed during training so earlier skills are replayed, not forgotten):

| Stage | Skill | Goal offsets sampled from the start state |
|---|---|---|
| 1 | Stabilization | none (hold the trimmed state) |
| 2 | Vertical control | altitude ±20…100 m |
| 3 | Speed control | airspeed ±1.6…8 m/s |
| 4 | Heading control | heading ±18…90° |
| 5 | Combined goals | altitude ±150 m, speed ±10 m/s, heading ±150°, independently, some goals masked |

Observation (24 values, normalization in `goal_env.build_goal_observation`): coarse and fine altitude
error, speed error, vertical speed, roll, pitch, body rates, sideslip, sin / cos / linear heading error
(wrap-around safe), absolute altitude and speed context, the targets, the three goal flags, and the four effective
(lagged) control positions.
Actions: elevator, aileron, rudder, throttle in [-1, 1].

---

## 2. Installation (Arch Linux)

```bash
sudo pacman -S --needed python python-pip git
cd xplane-autopilot
python -m venv .venv
source .venv/bin/activate
```

**PyTorch.**  The Tesla P100 is a Pascal card (compute capability 6.0).  PyTorch **2.14 is the last release
with prebuilt Pascal wheels** (CUDA 12.6 build); from 2.15 they are no longer published.  So `torch` is deliberately
not in `requirements.txt`; install it pinned:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
# or all of it:  ./scripts/install_p100.sh        (never replaces an existing torch unless --force)
python -m autopilot check     # CUDA, GPU name, compute capability, sm_60 kernels, tensor op, NN forward+backward
```

`python -m autopilot check` prints a clear pass/fail per step with instructions.  The trainer also checks at startup
and stops with the same instructions if your torch build has no kernels for the GPU.  The installer first runs
`pip install --dry-run` to confirm the pinned wheel exists for your Python, and reports failures instead of hiding them.  Use a Python version for which a 2.14 wheel exists (3.11–3.13 should be safe; Arch's newest Python may be
too new, then use `uv`/`pyenv`).  For a newer GPU or CPU-only, take the matching command from pytorch.org.

You need an NVIDIA driver on the machine that holds the GPU (`nvidia` / `nvidia-dkms` on Arch).
CPU-only works too (`--index-url https://download.pytorch.org/whl/cpu`): slow, but fine for tests.

The TUI itself needs only the Python standard library (`curses`) and a UTF-8 terminal of at least
72×20 characters (100×30 recommended).

---

## 3. First run: verify before you train

```bash
source .venv/bin/activate
python -m autopilot check                 # GPU / PyTorch compatibility
python -m autopilot.sim.physics_report    # aircraft model: trim, modes, polarity, settling (all must say ok)
python -m autopilot.sim.flight_env   # Stage-1 env smoke test + throughput + VRAM
python -m autopilot test                  # full suite (policy math, PPO update, KL stop, checkpoints, rollback,
                                          # supervisor safety, physics, reward, TUI logic)
```

Expected physics report (nominal 172SP-like model, 55 m/s IAS at 1000 m): trim residuals ~1e-6, short period
ωn ≈ 5.3 rad/s (ζ 0.55), phugoid period ≈ 31 s (ζ 0.12), roll subsidence τ ≈ 0.09 s, Dutch roll ωn ≈ 3 rad/s (ζ 0.21),
stable spiral, stall ≈ 52 kt IAS, climb ≈ 540 ft/min, full-aileron roll ≈ 51 °/s, correct control polarity with adverse
yaw.  These are *typical light-aircraft ranges*, a plausibility screen, not proof the model matches X-Plane's 172SP.

---

## 4. Using the terminal UI

```bash
python -m autopilot            # or ./scripts/tui.sh
```

Everything is on the keyboard.  **`?` shows the key map inside the UI.**

### Global keys

| Key | Action |
|---|---|
| `Tab` / `Shift-Tab`, `1`–`7` | switch tab |
| `s` | start training with the values in the Config tab |
| `p` | pause / resume (takes effect after the current PPO update) |
| `x` | graceful stop: finishes the update, saves `latest.pt` |
| `X` | stop via SIGTERM — same graceful result as `x` (trainer traps it, saves `latest.pt`); works even if the control file is not being read |
| `K` | **kill -9** the trainer (asks for confirmation; nothing is saved, resume from the last `latest.pt`) |
| `e` | evaluate now |
| `c` | save checkpoint now |
| `[` / `]` | curriculum stage down / up (live if running, otherwise sets the start stage) |
| `a` | toggle auto-curriculum |
| `?` | help |
| `q` | quit (if training is running: **d**etach and leave it running, **s**top and quit, **c**ancel) |

### Tabs

1. **Dashboard** — progress bar, speed, ETA, stage, losses, entropy, KL, return history sparkline,
   last evaluation, recent events.
2. **Config** — all parameters.  `Up/Down` (or `k/j`) move, `Enter` edits (type the new value, `Enter` accepts,
   `Esc` cancels, the first typed character replaces the old value, `Ctrl-U` clears), `Space` toggles on/off,
   `d` restores the default.  Parameters marked `*` (learning rate, entropy coefficient, clip, target KL,
   auto-curriculum, advance threshold, min stage steps, mixing ratio, eval/save intervals) are **sent live**
   to a running trainer; others apply to the next launch.  Changed values are highlighted.
3. **Curriculum** — the five stages with their latest evaluation success.  `Enter` jumps to the selected stage.
4. **Eval** — table per stage (success, survival, mean altitude / speed / heading error) and score history.
5. **Runs** — all runs in `runs/`.  `Enter` attaches, `R` resumes the selected run from its `latest.pt`,
   `N` prepares a new run.
6. **Logs** — live `train.log`.  `f` toggles follow, arrows / `PgUp` / `PgDn` scroll, `End` follows.
7. **Agent** — audit log of the LLM supervisor (section 10): its reasoning, each proposed action, applied or rejected.

### Typical session

1. `python -m autopilot`, press `2`, adjust e.g. `total_timesteps`, `num_envs` (leave `0` for auto).
2. Press `s`.  The UI switches to the Dashboard.  The first update takes a while (CUDA warm-up).
3. Watch the Dashboard.  `4` shows evaluations; with auto-curriculum on, the stage advances by itself once the
   suite success reaches `advance_success` (0.85) after at least `min_stage_steps` steps in the stage.
4. Not happy with a stage?  `[` / `]` to move, or press `p`, tweak live parameters, press `p` again.
5. `x` to stop.  Later: `5`, select the run, `R` to resume.

The trainer is a separate detached process: closing the UI (choose *detach*) or the terminal does not stop it.
Start the UI again and it re-attaches to a live run automatically.

---

## 5. Headless use

```bash
python -m autopilot train --total-timesteps 50000000          # all flags: python -m autopilot train -h
./scripts/train_headless.sh --total-timesteps 50000000        # background, log in runs/<name>/train.log
python -m autopilot train --run-name myrun --resume auto      # continue runs/myrun
python -m autopilot eval --checkpoint runs/<run>/autopilot_weights.pt
python -m autopilot eval --checkpoint runs/<run>/checkpoints/best.pt --alt-delta 80 --spd-delta -5 --hdg-delta 120
```

`train_gpu.py` and `evaluate.py` at the project root are thin shims for the same commands.
Even a headless run can be steered by the UI (it only needs the run folder).

### Sizing

`num_envs = 0` selects 1024 on a GPU and 128 on CPU.  Bigger is not automatically faster; with 2048 envs
and `num_steps` 64 one update is 131,072 steps.  Try `--num-envs 2048` / `4096` and compare `steps/s` on the Dashboard.
VRAM use is small (a few hundred MB).

---

## 6. Run folder

```
runs/<name>/
  command.txt             exact command(s) used (appended on every resume)
  config.json             all parameters of the last launch
  train.log               console output of the trainer
  metrics.jsonl           per-update metrics, evaluations, events (one JSON object per line)
  status.json             live state, read by the UI
  control.jsonl           commands sent by the UI / agent (pause, stage, set, reward, load, ...)
  changes.jsonl           trainer's record of every live change: old / proposed / applied, source, reason, accepted or not
  agent.jsonl             audit log of the LLM supervisor (written by the agent)
  autopilot_weights.pt    weights of the best checkpoint (deployment file)
  checkpoints/latest.pt   full state: model, optimizer, counters, reward statistics  (resume)
  checkpoints/best.pt     best evaluation score in the current stage
  checkpoints/stage_N_done.pt   snapshot when stage N was completed
```

---

## 7. How training works

* **Policy**: shared 256-256 tanh backbone, **tanh-squashed Gaussian**: `u ~ N(mean, std)`, `a = tanh(u)`,
  `log π(a) = log N(u) − Σ log(1 − tanh²(u))`, computed with the stable form `2(log 2 − u − softplus(−2u))`.  PPO stores the
  *pre-tanh* sample `u` and evaluates old and new log-probabilities on it.  Entropy has no closed form; the unbiased
  one-sample estimate `H_gauss + log(1 − tanh²(u_s))` is used.  Deterministic inference is `tanh(mean)`.
* **PPO**: GAE (γ 0.99, λ 0.95), clip 0.2, advantage normalization, gradient clipping, reward scaling by the running std of
  discounted returns.  Termination cuts the value chain; a **time-limit truncation** bootstraps from `V(final_obs)` (already
  in normalized-reward units, so it is added after scaling).
* **Metrics** are sample-weighted means over *all* minibatches of the update (policy / value loss, entropy, approx-KL, clip
  fraction, pre-clip gradient norm, optimizer-step count; explained variance over the whole batch).
* **KL early stop**: after each epoch, the mean approx-KL (k3 estimator) of that epoch's minibatches is compared with
  `target_kl`; if larger (or not finite) the update stops after that epoch.  Per-epoch, so one noisy minibatch cannot stop it.
* **Resets**: *trimmed* (θ = α_trim for this environment's own randomized parameters, wings level, zero rates, controls at
  trim, no initial turbulence) and *perturbed* (trim + random attitude / rates / control offsets).  `reset_mode` "mixed"
  uses 70 % perturbed; **evaluation always starts trimmed**.
* **Observation (24)**: the 20 goal-conditioned values plus the four effective (lagged) control positions, so the actuator lag
  is observable.  `OBS_SPEC_VERSION = 2`.
* **Reward** (task-aware; each term is logged separately on the dashboard and in `metrics.jsonl → reward_terms`):
  `survive` (+1) · `track` (bounded pseudo-Huber error of active goals) · `progress` (potential-based: error reduction) ·
  `goal_bonus` (all active goals within tolerance) · `bank` / `pitch` (small cost that fades out while a turn / climb is
  commanded, plus a strong cost only beyond a *limit* that grows with the commanded maneuver — no ideal angle is assumed) ·
  `rates` · `sideslip` · `smooth` · `speed_band`.  Terminal penalty −50.
* The policy runs at 25 Hz (`decimation` 2 on the 50 Hz physics); the actuator lag (τ = 0.15 s) is in the physics.
  Sensor noise, per-episode bias, wind / turbulence and ±10–25 % parameter randomization are on during training.
* **Evaluation** uses fixed goal suites on a separate environment.  Success = survived the 60 s episode **and** ended within
  15 m / 3 m/s / 8° of every active goal.

---

## 7b. Checkpoints, compatibility, rollback

A full checkpoint (`checkpoints/*.pt`) stores: format version, `obs_dim`, `obs_spec_version`, action distribution, policy
config, policy, optimizer, **training state** (counters, curriculum stage and stage start, best score, reward-normalization
statistics, current live hyper-parameters and reward weights, agent change history), **random generator states**
(torch, CUDA, both environments) and the launch arguments.  There is no learning-rate scheduler and no observation
normalization statistics (the observation normalization is a fixed function), so none are stored.

Loading checks version, observation layout and action distribution and **refuses incompatible files** with an
explanation — checkpoints from before this release (20-value observation, plain Gaussian policy) cannot be loaded; start a
new run.  *Resume* restores everything including RNG.  *Rollback* (command `load`, the agent's `rollback`) restores the same
complete state except the RNG, then resets the environments, so policy, optimizer, normalization, curriculum and live values
are always consistent with each other.  `autopilot_weights.pt` (best checkpoint, weights only) carries the same metadata.

---

## 8. Known limits (honest list)

* The torch-dependent parts were never executed (section 0).  Expect to fix a few things on first execution.
* The aerodynamic model is generic light-aircraft (180 hp engine, 17.5° mean aileron travel, Roskam-class derivatives).
  It is internally consistent and plausible (section 3) but not fitted to X-Plane's 172SP: compare step responses and tune `AircraftParams`.
  The sim-to-real gap is untested.  There is no X-Plane bridge in this archive yet.
* The 172SP climbs only ~3 m/s, so within a 60 s episode a climb of more than ~150 m cannot finish.  Training goals
  are therefore limited to ±150 m; the saturating altitude-error inputs let the policy climb toward larger goals, but a
  4000 ft climb (≈ 600 m) is a multi-minute task that has not been trained or tested.
* Heading goals above ~150° may not complete within one episode (turn rate ≈ 4–5°/s at moderate bank).
* The aircraft is airborne-only: ground roll, takeoff, ILS and landing are not implemented (no ground model).
  Extension points: add observation channels in `build_goal_observation`, a new row in `STAGE_TABLE`, ground forces in
  `BatchedFlightDynamics._derivs`.
* Goal units inside the environment are metres, m/s (indicated) and radians; converting user input
  (2000 ft = 609.6 m, 100 kt = 51.4 m/s) belongs in the future bridge / goal GUI.
* The TUI relies on Linux (`/proc`) to detect trainer processes.

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| State shows `CRASHED` | open the **Logs** tab (`6`); the traceback is there |
| `torch.cuda.is_available()` is False | driver / wheel mismatch, see section 2 |
| *no kernel image is available* | torch newer than 2.14 has no Pascal kernels: `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126` |
| Out-of-memory | lower `num_envs` or `minibatch_size` |
| Loss becomes NaN | stop, lower `lr`, check `entropy` and `approx_kl` on the Dashboard; the physics sanitizes NaN states and ends those episodes |
| Stage never advances | lower `advance_success` (live), or move with `]` |
| Garbled box-drawing characters | use a UTF-8 locale (`LANG=en_US.UTF-8`); the UI falls back to ASCII otherwise |
| "Terminal too small" | enlarge the terminal (≥ 72×20) |
| UI says run exists | pick another `run_name`, or resume it from the Runs tab with `R` |


---

## 10. Letting a local LLM (Qwen2.5-Coder-14B Q4) supervise training

The model gets **tools, not a shell**: it cannot execute shell commands or Python, edit raw network weights, or touch
files outside the run.  Each cycle (default 5 min) it sees a JSON summary and answers with one JSON object of actions.

**Safety design**
* **Dry-run is the default.**  Real changes need `--apply` *and* typing `APPLY` at a prompt (`--yes` skips the prompt for
  scripts).  Without authorization even `apply=True` calls are validated and logged only.
* **The trainer reports the truth.**  `status.json` contains the *current value of every tunable* (`params`,
  `reward_weights`).  A proposal is **rejected** if the current value is missing, or the status is older than 15 min.
* **Two validation layers with the same rules** (`rl/live.py`): the agent tool layer *and* the trainer itself.  A forged
  `control.jsonl` line is rejected by the trainer too.  Rules: known name only; correct type (booleans are not numbers;
  strings, `None`, lists rejected); finite (no NaN / ∞); inside the permitted range of that parameter; for agent changes a
  **maximum change factor per proposal** (e.g. `lr` ×3, `ent_coef` ×3, `clip_coef` ×1.5, `target_kl` ×2, `vf_coef` ×2,
  reward weights ×2 — so `ent_coef 0.005→0.05`, `clip_coef 0.2→0.4`, `target_kl 0.03→0.1` are all rejected) and **at least 5 PPO
  updates between agent changes of the same value**, plus a time cooldown.
* **Audit**: `agent.jsonl` records every proposal (accepted or rejected) with old / proposed / applied value and reason;
  `changes.jsonl` is the trainer's own record.  Tab 7 shows the agent log.
* Tunables: `lr, clip_coef, ent_coef, target_kl, vf_coef, advance_success, min_stage_steps, mix_current, eval_interval,
  save_interval, auto_curriculum`, all reward weights, stage, pause / resume / evaluate / save, **rollback to a checkpoint**
  (restores the complete consistent state, section 7b).  `stop` only with `--allow-stop`.

Serve the model through an OpenAI-compatible endpoint, for example:

```bash
llama-server -m qwen2.5-coder-14b-instruct-q4_k_m.gguf -c 8192 --port 8080 -ngl 99   # llama.cpp
# or Ollama:  ollama pull qwen2.5-coder:14b     (endpoint http://127.0.0.1:11434/v1)
```

A 14B Q4 model needs ~9–10 GB of memory: **do not put it on the P100 that is training**.  Use another GPU, the CPU (slow but
fine for a 5-minute cadence) or another machine (`--url`).

```bash
python -m autopilot agent --run <name> --url http://127.0.0.1:8080/v1 --model qwen2.5-coder-14b-instruct          # DRY-RUN
python -m autopilot agent --run <name> --url http://127.0.0.1:11434/v1 --model qwen2.5-coder:14b --apply          # asks for APPLY
```

Run dry-run for a day first.  A 14B model is a mediocre RL tuner, and changing reward weights mid-run shifts the value-function
scale (a transient).  The tool layer and loop are tested against a fake LLM server; no real Qwen model was used.
