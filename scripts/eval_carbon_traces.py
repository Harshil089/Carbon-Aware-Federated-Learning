"""Does pricing clients at their grid's current carbon intensity help?

    python scripts/eval_carbon_traces.py                  # 8 seeds, writes results/carbon_traces/
    python scripts/eval_carbon_traces.py --seeds 0-1 --rounds 200

Energy only, no training (selection does not depend on accuracy). Energy and CO2 are simulated,
and the four regional carbon-intensity traces are SYNTHETIC daily shapes from
fl_pipeline.carbon_intensity.synthetic_region_traces, not measurements of real grids.

50 clients from the four measured node profiles, spread over four regions (coal-heavy,
solar-heavy, wind-heavy, hydro) so that every region has every kind of PC. 10 clients per round,
1,500 rounds (about seven hours of training), +-10% per-round speed jitter, slack capping at
exponent 2.64 with margin 0.10. Each seed starts at a random hour of the day. The coordinator stays
on a fixed 0.675 kg/kWh. All CO2 is measured with each client's live intensity.

Policies (slack-matched selection with alpha 0.5 and V 5 unless named):
- sms_one_value   every client priced at 0.675 kg/kWh, blind to where it is (the repo default)
- sms_region_mean each client priced at its region's daily mean
- sms_live        each client priced at its region's intensity right now (grid_now=...)
- random10        random selection with capping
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

from fl_pipeline.carbon_intensity import ClientCarbonSchedule, synthetic_region_traces  # noqa: E402
from fl_pipeline.clients import FederatedClient  # noqa: E402
from fl_pipeline.network_energy import simulate_round_telemetry  # noqa: E402
from fl_pipeline.rl_env import compute_gini  # noqa: E402
from fl_pipeline.schedulers import SlackMatchedScheduler  # noqa: E402

N, K = 50, 10
GAMMA, MARGIN, MIN_SPEED, JITTER = 2.64, 0.10, 0.4, 0.10
BASE_TRAIN, GRID, AGG, COORD_W = 16.0, 0.675, 0.45, 30.0
PROFILES = {"PC1": (1.00, 20.53, 7.0, 0.30), "PC2": (1.10, 86.2, 9.0, 0.45),
            "PC3": (1.54, 209.4, 13.0, 0.60), "PC4": (1.35, 35.9, 11.0, 0.45)}
NAMES = ["PC1", "PC2", "PC3", "PC4"]
REGIONS = ["coal_heavy", "solar_heavy", "wind_heavy", "hydro"]
POLICIES = ["sms_one_value", "sms_region_mean", "sms_live", "random10"]


def make_clients():
    out = []
    for i in range(N):
        sp, act, idle, net = PROFILES[NAMES[i % 4]]
        out.append(FederatedClient(client_id=i, name=f"{NAMES[i % 4]}_{i}", ram_gb=16, gpu_vram_gb=0,
                                   relative_speed=sp, active_power_w=act, idle_power_w=idle,
                                   bandwidth_mbps=100.0, grid_kgco2_per_kwh=GRID,
                                   base_network_latency_s=net))
    return out


def run(seed, policy, rounds):
    traces = synthetic_region_traces()
    region = [REGIONS[(i // 4) % 4] for i in range(N)]
    start = float(np.random.default_rng(8000 + seed).uniform(0, 24 * 3600))
    sched_grid = ClientCarbonSchedule([traces[r] for r in region], start_offset_s=start)
    clients = make_clients()
    sms = SlackMatchedScheduler(k=K, alpha=0.5, tradeoff_v=5.0, base_train_seconds=BASE_TRAIN,
                                aggregation_seconds=AGG, coordinator_power_w=COORD_W,
                                coordinator_grid_kgco2_per_kwh=GRID, cap_exponent=GAMMA,
                                cap_margin=MARGIN, cap_min_speed=MIN_SPEED)
    jit_rng = np.random.default_rng(4000 + seed)
    sel_rng = np.random.default_rng(3000 + seed)
    means = sched_grid.means()
    t = co2 = 0.0
    counts = np.zeros(N)
    by_region = {r: 0.0 for r in REGIONS}
    for r in range(rounds):
        live = sched_grid.intensities(t)
        jit = jit_rng.uniform(1 - JITTER, 1 + JITTER, size=N)
        if policy == "random10":
            sel = tuple(sorted(sel_rng.choice(N, size=K, replace=False).tolist()))
        else:
            grid_now = {"sms_one_value": None, "sms_region_mean": means, "sms_live": live}[policy]
            sel = sms.select(clients, round_idx=r, k=K, grid_now=grid_now)
        ids = list(sel)
        tel = simulate_round_telemetry(
            [clients[i] for i in ids], list(range(K)), base_train_seconds=BASE_TRAIN, aggregation_seconds=AGG,
            coordinator_power_w=COORD_W, coordinator_grid_kgco2_per_kwh=GRID, speed_multipliers=jit[ids],
            grid_overrides=live[ids], slack_cap_exponent=GAMMA, slack_cap_margin=MARGIN,
            slack_cap_min_speed=MIN_SPEED)
        co2 += tel.total_co2_g
        t += tel.round_latency_s
        counts[ids] += 1
        for j, i in enumerate(ids):
            by_region[region[i]] += 1
    share = {k: v / (rounds * K) for k, v in by_region.items()}
    return dict(co2=co2, time=t, gini=compute_gini(counts), min_count=int(counts.min()), region_share=share)


def ci95(vals):
    v = np.asarray(vals, float)
    n = len(v)
    tc = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}.get(n, 1.96)
    h = tc * v.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "carbon_traces"))
    a = ap.parse_args(argv)
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    raw = {p: [run(s, p, a.rounds) for s in seeds] for p in POLICIES}
    lines = ["| Policy | CO2 (g) | Time (h) | Gini | CO2 vs sms_one_value (%) | Rounds share coal/solar/wind/hydro |",
             "|---|---:|---:|---:|---:|---|"]
    summary = {}
    for p in POLICIES:
        rs = raw[p]
        pct = ci95([100 * (r["co2"] / b["co2"] - 1) for r, b in zip(rs, raw["sms_one_value"])])
        share = {k: float(np.mean([r["region_share"][k] for r in rs])) for k in REGIONS}
        summary[p] = dict(co2=ci95([r["co2"] for r in rs]), time_s=ci95([r["time"] for r in rs]),
                          gini=ci95([r["gini"] for r in rs]), co2_pct_vs_one_value=pct, region_share=share)
        lines.append(f"| {p} | {summary[p]['co2'][0]:.0f} | {summary[p]['time_s'][0] / 3600:.2f} | "
                     f"{summary[p]['gini'][0]:.2f} | {pct[0]:+.1f} [{pct[1]:+.1f}, {pct[2]:+.1f}] | "
                     + " / ".join(f"{share[k]:.2f}" for k in REGIONS) + " |")
    live_vs_mean = ci95([100 * (r["co2"] / b["co2"] - 1) for r, b in zip(raw["sms_live"], raw["sms_region_mean"])])
    lines.append("")
    lines.append(f"sms_live vs sms_region_mean: {live_vs_mean[0]:+.1f}% CO2 "
                 f"[{live_vs_mean[1]:+.1f}, {live_vs_mean[2]:+.1f}]")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(dict(seeds=seeds, rounds=a.rounds, traces="SYNTHETIC_ILLUSTRATIVE", summary=summary,
                       live_vs_region_mean_pct=live_vs_mean), fh, indent=1)
    md = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write(md)
    print(md)
    return summary


if __name__ == "__main__":
    main()
