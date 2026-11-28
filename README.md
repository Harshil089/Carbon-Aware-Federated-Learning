# Federated Computing Lab

**A Multi-Objective Reinforcement Learning Model for Optimizing the Latency–Carbon Trade-off in Federated Computing**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![NumPy](https://img.shields.io/badge/engine-NumPy-013243)
![Runs offline](https://img.shields.io/badge/runs-offline%20after%20setup-success)
![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue)

A working Python simulation and local browser console for one question: **which computers should train in each federated learning round, and how fast should they run, to keep accuracy high while cutting time, energy and CO₂?**

Run experiments, compare selection policies, replay client participation, inspect exact parameters, and export a completed run.

---

## At a glance

| | |
|---|---|
| **What it trains** | A real softmax classifier with sample-weighted FedAvg, on synthetic non-IID data, CPU only |
| **Who trains** | 4 virtual clients (PC1 to PC4) whose speed and power come from wall-meter readings where available |
| **What it compares** | All-client FedAvg, fastest two, lowest-energy two, a tabular Q-learning scheduler, and optional slack-aware power capping |
| **What it reports** | Final accuracy, round time, energy (Wh) and CO₂ (g), with 95% confidence intervals over paired repeats |
| **What is real vs modelled** | Accuracy comes from real training. Time, energy and CO₂ are modelled from the node profiles. Every output file labels which is which |

---

## Start in 3 steps

### Windows

1. Extract the whole project folder.
2. Double-click **START_DEMO.bat**. The launcher reuses the installed `.venv`, or creates one using Python 3.10+ and installs NumPy and Matplotlib if needed.
3. Keep the console window open. The browser opens automatically, normally at **http://127.0.0.1:8765/**. If that port is busy, the console prints the selected port. Choose **Quick demo**, then **Run Simulation**.

First-time dependency setup needs internet. After setup, the app and simulation work offline. `START_WINDOWS.bat` opens the same app.

### Linux / macOS

```bash
bash START_DEMO.sh
```

Needs Python 3.10+ installed.

### Command line only

```bash
python run_project.py --rounds 20 --episodes 130 --repeats 5 --sensitivity 70
```

Additional flags: `--target 0.80`, `--local-epochs 2`, `--learning-rate 0.23`, `--seed 42`, `--latency-weight 0.018`, `--carbon-weight 0.32`, and `--output PATH`.

---

## How one round works

```mermaid
flowchart LR
    A[Client data<br/>synthetic, non-IID] --> B{Scheduler<br/>picks clients}
    B -->|FedAvg all 4| C[Selected clients<br/>train locally]
    B -->|Fastest 2| C
    B -->|Lowest-energy 2| C
    B -->|Q-learning| C
    C --> D[FedAvg<br/>sample-weighted average]
    D --> E[Global model<br/>accuracy measured]
    C --> F[Energy model<br/>active + idle + coordinator]
    P[Optional:<br/>slack-aware power capping] -.-> F
    F --> G[CO₂ = Wh × grid factor]
    E --> H[(Results, charts,<br/>dashboard)]
    G --> H
    E -. validation accuracy .-> B
```

1. The **scheduler** picks a subset of clients (2, 3 or 4).
2. Each selected client **trains locally** for 2 epochs on its own data.
3. The server **averages** the weights (FedAvg).
4. The **energy model** works out the round's time, energy and CO₂. The round lasts as long as the slowest selected client. Clients that are switched on but not training still draw idle power.
5. The Q-learning scheduler sees only **validation** accuracy, never the test set.

---

## Selection policies

| Policy | Picks | Idea |
|---|---|---|
| **FedAvg (all 4)** | Every client, every round | Best accuracy, highest energy |
| **Fastest 2** | The two clients with the lowest estimated round time | Shortest rounds |
| **Lowest-energy 2** | The two clients with the lowest estimated active energy | Lowest CO₂ |
| **Q-learning** | A learned subset of 2 to 4 clients per round | A tunable trade-off between accuracy, time and CO₂ |
| **Slack-aware power capping** (option) | Keeps the policy's clients, slows the fast ones | Fast clients finish when the slowest one does, so less energy is wasted while waiting |
| **Slack-matched selection** (new) | K clients per round, chosen with their capped CO₂ at each possible deadline | Picks clients whose speeds fit together, so capping saves the most, while a fairness queue keeps everyone training |

---

## Results (full default run, 20 rounds, 5 paired repeats)

Accuracy comes from real training on synthetic data. Time, energy and CO₂ are modelled.

| Policy | Final accuracy | Total time | Total energy | Total CO₂ |
|---|---:|---:|---:|---:|
| FedAvg (all 4) | 83.92% | 338.8 s | 26.96 Wh | 18.20 g |
| Fastest 2 | 82.31% | 254.4 s | 17.87 Wh | 12.06 g |
| Lowest-energy 2 | 82.21% | 337.2 s | 9.40 Wh | 6.35 g |
| Q-learning | 82.57% | 310.3 s | 15.17 Wh | 10.24 g |

No policy wins on all three of accuracy, time and CO₂. The Q-learner sits between the two fixed rules.

<p align="center">
  <img src="results/tradeoff.png" alt="Accuracy against CO2 for each policy" width="48%">
  <img src="results/cumulative_carbon.png" alt="Cumulative CO2 by round for each policy" width="48%">
</p>

### Slack-aware power capping (new)

In a synchronous round every client waits for the slowest one, so fast clients run at full power and then sit idle. Capping slows each fast client so that it finishes just before the expected straggler. Every client still computes the same update, so **accuracy does not change**.

How much it saves depends on how fast power rises with speed (the power-to-speed exponent). The two measured PCs imply an exponent of about 2.6. That value compares two different CPUs, so it is an estimate until one machine is measured at several speed settings.

All-client FedAvg with capping. Caps are set from predicted times and aimed 10% early to absorb timing jitter. Change versus uncapped, mean over 5 paired repeats:

| Power-to-speed exponent | CO₂ and energy | Round time | Accuracy |
|---|---:|---:|---|
| 1.0 (power grows in step with speed) | 0.0% | +0.2% | identical |
| 1.5 | −6.4% | +0.2% | identical |
| 2.0 | −11.9% | +0.2% | identical |
| 2.64 (implied by PC2 vs PC3) | −17.9% | +0.2% | identical |
| 3.0 | −20.8% | +0.2% | identical |

Capping also stacks on top of selection: with the Q-learning scheduler it removes a further 6.6% to 11.7% of CO₂ (exponent 2 to 3). Dropping to the two lowest-energy clients still emits less in total, but loses 1.7 accuracy points that capping keeps.

Turn it on through `FederatedRLEnv(..., slack_cap_exponent=2.0, slack_cap_margin=0.10)` or the same arguments on `simulate_round_telemetry`. Leaving `slack_cap_exponent` unset keeps the original energy model and the results above.

| Option | Default | Meaning |
|---|---|---|
| `slack_cap_exponent` | `None` (off) | Power-to-speed exponent of the capped clients |
| `slack_cap_margin` | `0.0` | Aim this fraction earlier than the predicted straggler finish |
| `slack_cap_min_speed` | `0.4` | Slowest allowed speed, as a fraction of full speed |
| `slack_cap_oracle` | `False` | Use realised instead of predicted times (an upper bound) |

### Slack-matched selection (new)

With capping on, a client's energy depends on the round deadline, and the deadline is set by the slowest client chosen. So the cost of a group is not the sum of fixed per-client costs. `SlackMatchedScheduler` solves each round exactly:

1. Every client's predicted finish time is tried as the deadline.
2. Each client that can finish by that deadline is priced at its capped CO₂ for it.
3. The K clients with the lowest `V × CO₂ − queue` are taken, and the group is scored at its own deadline.
4. The best deadline wins. Each client's queue then grows by `alpha × K / N` and drops by 1 when it trains.

The queue guarantees every client trains at least `alpha` times the average rate in the long run. There is no learning and no training-time state.

50 clients, 10 per round, 100 rounds, real MNIST training (Dirichlet 0.1 split), 8 paired seeds. Energy and CO₂ are simulated with capping at exponent 2.64:

| Policy | Accuracy | Worst-client accuracy | CO₂ |
|---|---:|---:|---:|
| Random 10 | 95.2% | 82.4% | 173 g |
| Q-learning (tabular) | 93.8% | 81.0% | 171 g |
| **Slack-matched, alpha 0.5** | **96.5%** | **90.5%** | **122 g** |

Against random selection it cuts CO₂ by 29.4% (95% CI 28.7 to 30.1). Pricing clients with the uncapped model instead costs 9.7% more CO₂, so the deadline-aware pricing is where the saving comes from. Setting alpha to 1 (equal participation) groups fast clients into short rounds with no slack and ends up 3.9% above random.

```python
from fl_pipeline import SlackMatchedScheduler
sched = SlackMatchedScheduler(k=10, alpha=0.5, tradeoff_v=5.0, cap_exponent=2.64, cap_margin=0.10)
```

| Option | Default | Meaning |
|---|---|---|
| `k` | `2` | Clients per round |
| `alpha` | `0.5` | Guaranteed share of the average participation rate (0 to 1) |
| `tradeoff_v` | `5.0` | Weight on CO₂ against the fairness queue |
| `cap_exponent` | `2.64` | Power-to-speed exponent used for pricing; `None` prices without capping |
| `online_timing` | `False` | Learn each client's training time from the rounds it runs |
| `timing_smoothing` | `0.3` | Weight of the newest measurement in that moving average |

It also runs in the default experiment as **SlackMatched** with K = 2.

#### Reproduce the 50-client results

```bash
pip install torch torchvision
python scripts/reproduce_ccgrid50.py            # 8 seeds, 4 processes, about 1.5 hours on 4 cores
python scripts/reproduce_ccgrid50.py --quick    # 2 seeds, 5 rounds: checks the setup in about a minute
```

The published per-seed results are already in `results/ccgrid50/`, and `--merge-only` rebuilds the summary from them in a second. A full run downloads MNIST, runs every policy in the table above plus the lowest-energy-10 set, both Q-learners and the two SMS ablations, and writes `results/ccgrid50/summary.md` with means and paired 95% confidence intervals. Runs are deterministic: seed 0 reproduces the published per-seed numbers exactly.

#### Learning training times as it runs

The scheduler and the caps both rely on each client's predicted training time. A profile can be wrong: a laptop throttles, another job shares the CPU, or the benchmark is old. With `online_timing=True` the scheduler starts from the profile and updates each client's time from every round it runs. Pass `scheduler.predicted_train_seconds(clients)` to `simulate_round_telemetry(slack_cap_predicted_train_s=...)` so the caps use the same estimates.

`python scripts/eval_online_timing.py`: 50 clients, 100 rounds, 8 seeds, energy only and simulated. A random 20% of clients run at 0.6 times their profile speed:

| Case | Slack-matched CO₂ | Round time | Late rounds |
|---|---:|---:|---:|
| Profiles right, fixed times | 122 g | 1,724 s | 0 |
| Profiles right, learned times | 121 g (−1.2%) | 1,763 s | 0.1 |
| 20% throttled, fixed times | 152 g | 2,544 s | 21.6 |
| 20% throttled, learned times | 124 g (−18.7%) | 2,303 s | 7.5 |
| 20% throttled from round 50, fixed | 137 g | 2,133 s | 10.6 |
| 20% throttled from round 50, learned | 125 g (−8.9%) | 2,041 s | 3.9 |

A late round is one that ends more than 10% after its slowest client would have finished uncapped. With random selection, learned times cut CO₂ by 15.5% in the throttled case, so the gain also comes from better caps, not only better selection.

#### Hourly grid carbon per client

`fl_pipeline.carbon_intensity` gives each client an hourly carbon-intensity trace (`CarbonIntensityTrace`, `ClientCarbonSchedule`). `SlackMatchedScheduler.select(..., grid_now=...)` prices clients at their current intensity, and `simulate_round_telemetry(grid_overrides=...)` measures with it. Load real hourly data with `CarbonIntensityTrace.from_csv(path, grams=True)`.

`python scripts/eval_carbon_traces.py`: 50 clients spread over four regions, 1,500 rounds (about 7 hours), 8 seeds. The four regional traces are **synthetic** daily shapes (coal-heavy, solar-heavy, wind-heavy, hydro), not measured grids, and energy is simulated:

| Pricing | CO₂ | vs one value for everyone |
|---|---:|---:|
| One value for every client (0.675 kg/kWh) | 1,031 g | |
| Each region's daily mean | 957 g | −7.3% |
| Each region's intensity right now | 948 g | −7.9% |
| Random selection | 1,383 g | +34.0% |

Knowing which grid each client is on is what saves carbon. Knowing the hour adds only 0.7% on these traces, which is not significant (95% CI −2.7% to +1.3%), because the fairness queue still makes every region train.

---

## The console

| Tab | What you see |
|---|---|
| **Run** | Choose a preset. Progress and log messages come from the Python process |
| **Overview** | Final accuracy, estimated latency, energy, carbon and target hit rate side by side |
| **Charts** | Learning progress and the latency–carbon trade-off |
| **Client replay** | Pick a policy and trial, then play its recorded client selections |
| **Parameters** | The exact settings behind the displayed results |
| **Export run ZIP** | The CSVs, charts, parameter record, offline dashboard and log |

See `DEMO_GUIDE.md` for a short demonstration sequence.

---

## Default parameters

| Setting | Quick demo | Full experiment |
|---|---:|---:|
| Federated rounds | 12 | 20 |
| RL training episodes | 35 | 130 |
| Performance repeats | 3 | 5 |
| Sensitivity samples | 12 | 70 |
| Comparison target | 80% | 80% |
| Local epochs | 2 | 2 |
| Local learning rate | 0.23 | 0.23 |
| Dataset seed | 42 | 42 |
| Latency penalty | 0.018 | 0.018 |
| Carbon penalty | 0.32 | 0.32 |

Both presets use four clients, 250 training examples per client, 1,500 test examples, three classes, and two features plus a bias term. The model is a softmax linear classifier. Data are synthetic and non-IID; NumPy training runs on CPU.

Tabular Q-learning uses alpha 0.24, gamma 0.86, epsilon starting at 0.80 with a 0.06 floor, four training phases, and five accuracy buckets. Eleven actions select subsets of two, three, or four clients. The comparison target controls target-hit reporting. The reward has a separate 78% accuracy floor.

---

## Infrastructure parameters

Values from `config.json`. Active power is PC1's metered average (20.53 W) times the power ratio.

| Client | CPU | RAM | GPU VRAM | Speed ratio | Power ratio | Active W | Idle W | Network s | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| PC1 | Intel Core i7-12700 | 8 GB | — | 1.00 | 1.00 | 20.5 | 7 | 0.30 | Meter, needs re-verification |
| PC2 | Intel Core Ultra 5 235 | 16 GB | — | 1.10 | 4.20 | 86.2 | 9 | 0.45 | Meter, CIFAR-10 CPU, 3000 rounds |
| PC3 | Intel Core Ultra 7 265K | 32 GB | 8 GB | 1.54 | 10.20 | 209.4 | 13 | 0.60 | Meter, CIFAR-10 CPU, 3000 rounds |
| PC4 | Unknown | 16 GB | 4 GB | 1.35 | 1.75 | 35.9 | 11 | 0.45 | Assumed scenario |

Idle power and network time are assumptions for every node.

**Measured on the same CIFAR-10 FedAvg job:** PC3 finished 28.4% sooner than PC2 but used 73.9% more energy (0.480 kWh vs 0.276 kWh). Faster is not automatically greener.

The model uses 16 seconds of base client work, 0.45 seconds of aggregation, a 30 W coordinator, ±10% performance jitter, and a configured grid factor of 0.675 kg CO₂/kWh (CEA, FY 2025–26 Indian grid average). GPU memory describes hardware profiles and does not enable GPU training.

**Formulas**

- Round latency = longest selected client time (network + training) + aggregation.
- Energy = active work + idle clients + coordinator, in Wh.
- CO₂ (g) = Wh × grid factor (kg CO₂/kWh).
- Sensitivity scenarios vary power by ±35% and duration scaling by ±30% for clients 2–4.

Accuracy is computed on synthetic test data. Infrastructure latency, energy and carbon are modelled. The app reports the resulting trade-off without assuming RL beats every baseline.

---

## Project layout

```
.
├── run_project.py        # full experiment from the command line
├── demo_server.py        # local browser console
├── config.json           # node profiles, meter readings, provenance
├── fl_pipeline/          # engine: data, clients, FedAvg, energy model, schedulers, RL env
├── hardware/             # real multi-PC run with Flower (see hardware/README.md)
├── results/              # full default experiment and offline dashboard.html
├── runs/<run id>/        # app experiments, each with its log and run_parameters.json
├── paper/                # paper draft and figures
├── docs/                 # experiment protocol and measurement plan
├── DEMO_GUIDE.md         # short demonstration sequence
└── reference/            # earlier reference material, separate from the current demo
```

---

## Checks

```bash
python tests.py
python tests_demo.py
```

Close the console or press Ctrl+C there to stop the app. A browser tab alone does not execute Python. The offline dashboard keeps completed results available after the engine stops.
