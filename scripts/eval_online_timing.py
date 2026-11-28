"""Does learning train times online help when client profiles are wrong?

    python scripts/eval_online_timing.py                  # 8 seeds, writes results/online_timing/
    python scripts/eval_online_timing.py --seeds 0-1 --rounds 20

Energy only, no training: selection does not depend on accuracy, so CO2 and round time can be
compared without running FedAvg. Energy and CO2 are simulated by simulate_round_telemetry.

50 clients from the four measured node profiles, 10 per round, 100 rounds, +-10% per-round speed
jitter, slack capping at exponent 2.64 with margin 0.10. Scenarios:
- accurate    every profile is right (checks that learning costs nothing)
- throttled   a random 20% of clients run at 0.6x their profile speed from the start
- drift       the same 20% slow to 0.6x at round 50
Policies, all slack-matched selection (alpha 0.5, V 5) unless named:
- fixed       priced and capped from the profiles (what the repo did before)
- online      priced and capped from times learned each round (online_timing=True)
- oracle      priced and capped from the true speeds, which no real coordinator has
- random10_fixed / random10_online   random selection, caps from profiles or learned times
"""
import argparse
import json
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from fl_pipeline.clients import FederatedClient  # noqa: E402
from fl_pipeline.network_energy import simulate_round_telemetry  # noqa: E402
from fl_pipeline.schedulers import SlackMatchedScheduler  # noqa: E402

N, K = 50, 10
GAMMA, MARGIN, MIN_SPEED, JITTER = 2.64, 0.10, 0.4, 0.10
BASE_TRAIN, GRID, AGG, COORD_W = 16.0, 0.675, 0.45, 30.0
SLOW_FRACTION, SLOW_SPEED = 0.2, 0.6
PROFILES = {"PC1": (1.00, 20.53, 7.0, 0.30), "PC2": (1.10, 86.2, 9.0, 0.45),
            "PC3": (1.54, 209.4, 13.0, 0.60), "PC4": (1.35, 35.9, 11.0, 0.45)}
NAMES = ["PC1", "PC2", "PC3", "PC4"]
SCENARIOS = ["accurate", "throttled", "drift"]
POLICIES = ["fixed", "online", "oracle", "random10_fixed", "random10_online"]


def make_clients(speed_scale=None):
    out = []
    for i in range(N):
        sp, act, idle, net = PROFILES[NAMES[i % 4]]
        s = sp * (1.0 if speed_scale is None else float(speed_scale[i]))
        out.append(FederatedClient(client_id=i, name=f"{NAMES[i % 4]}_{i}", ram_gb=16, gpu_vram_gb=0,
                                   relative_speed=s, active_power_w=act, idle_power_w=idle,
                                   bandwidth_mbps=100.0, grid_kgco2_per_kwh=GRID,
                                   base_network_latency_s=net))
    return out


def scheduler(online=False):
    return SlackMatchedScheduler(k=K, alpha=0.5, tradeoff_v=5.0, base_train_seconds=BASE_TRAIN,
                                 aggregation_seconds=AGG, coordinator_power_w=COORD_W,
                                 coordinator_grid_kgco2_per_kwh=GRID, cap_exponent=GAMMA,
                                 cap_margin=MARGIN, cap_min_speed=MIN_SPEED, online_timing=online)


def run(seed, scenario, policy, rounds):
    rng = np.random.default_rng(9000 + seed)
    slow = rng.choice(N, size=int(SLOW_FRACTION * N), replace=False)
    jit_rng = np.random.default_rng(4000 + seed)
    sel_rng = np.random.default_rng(3000 + seed)
    profile_clients = make_clients()
    sched = scheduler(online=policy in ("online", "random10_online"))
    timer = sched  # random10_online uses the scheduler only to learn times
    co2 = lat = 0.0
    stragglers = 0
    for r in range(rounds):
        scale = np.ones(N)
        if scenario == "throttled" or (scenario == "drift" and r >= rounds // 2):
            scale[slow] = SLOW_SPEED
        jit = jit_rng.uniform(1 - JITTER, 1 + JITTER, size=N)
        true_train = BASE_TRAIN / np.array([c.relative_speed for c in profile_clients]) / scale
        if policy.startswith("random10"):
            sel = tuple(sorted(sel_rng.choice(N, size=K, replace=False).tolist()))
        elif policy == "oracle":
            sel = ORACLE[seed, scenario].select(make_clients(scale), round_idx=r, k=K)
        else:
            sel = sched.select(profile_clients, round_idx=r, k=K)
        if policy == "oracle":
            pred = true_train
        elif policy in ("online", "random10_online"):
            pred = timer.predicted_train_seconds(profile_clients)
        else:
            pred = None  # nominal profile times
        ids = list(sel)  # participants plus coordinator, as in the paper's energy accounting
        tel = simulate_round_telemetry(
            [profile_clients[i] for i in ids], list(range(K)), base_train_seconds=BASE_TRAIN,
            aggregation_seconds=AGG, coordinator_power_w=COORD_W, coordinator_grid_kgco2_per_kwh=GRID,
            speed_multipliers=(jit / scale)[ids], slack_cap_exponent=GAMMA, slack_cap_margin=MARGIN,
            slack_cap_min_speed=MIN_SPEED, slack_cap_predicted_train_s=None if pred is None else pred[ids])
        if policy in ("online", "random10_online"):
            timer.observe(tel, profile_clients)
        co2 += tel.total_co2_g
        lat += tel.round_latency_s
        # a round is late when it ends more than 10% after the slowest client's uncapped finish
        uncapped = max(c.base_network_latency_s + true_train[i] * jit[i]
                       for i, c in enumerate(profile_clients) if i in sel)
        stragglers += int(tel.round_latency_s - AGG > 1.10 * uncapped)
    return dict(co2=co2, time=lat, late_rounds=stragglers)


ORACLE = {}


def ci95(vals):
    v = np.asarray(vals, float)
    n = len(v)
    tc = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}.get(n, 1.96)
    h = tc * v.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "online_timing"))
    a = ap.parse_args(argv)
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    raw = {}
    for sc in SCENARIOS:
        for s in seeds:
            ORACLE[s, sc] = scheduler()
            for p in POLICIES:
                raw.setdefault(sc, {}).setdefault(p, []).append(run(s, sc, p, a.rounds))
    summary, lines = {}, ["| Scenario | Policy | CO2 (g) | Time (s) | Late rounds | CO2 vs fixed (%) |",
                          "|---|---|---:|---:|---:|---:|"]
    for sc in SCENARIOS:
        summary[sc] = {}
        for p in POLICIES:
            rs = raw[sc][p]
            base = raw[sc]["random10_fixed" if p.startswith("random10") else "fixed"]
            row = dict(co2=ci95([r["co2"] for r in rs]), time=ci95([r["time"] for r in rs]),
                       late_rounds=ci95([r["late_rounds"] for r in rs]),
                       co2_pct_vs_fixed=ci95([100 * (r["co2"] / b["co2"] - 1) for r, b in zip(rs, base)]))
            summary[sc][p] = row
            pct = row["co2_pct_vs_fixed"]
            lines.append(f"| {sc} | {p} | {row['co2'][0]:.1f} | {row['time'][0]:.0f} | "
                         f"{row['late_rounds'][0]:.1f} | {pct[0]:+.1f} [{pct[1]:+.1f}, {pct[2]:+.1f}] |")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(dict(seeds=seeds, rounds=a.rounds, summary=summary), fh, indent=1)
    md = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write(md)
    print(md)
    return summary


if __name__ == "__main__":
    main()
