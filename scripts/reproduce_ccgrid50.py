"""Reproduce the 50-client MNIST client-selection results in one command.

    python scripts/reproduce_ccgrid50.py                 # 8 seeds, 4 worker processes
    python scripts/reproduce_ccgrid50.py --seeds 0-3     # fewer seeds
    python scripts/reproduce_ccgrid50.py --quick         # 2 seeds, 5 rounds: checks the setup in about a minute
    python scripts/reproduce_ccgrid50.py --merge-only    # rebuild the summary from saved per-seed files

Needs torch and torchvision (requirements-optional.txt). MNIST is downloaded to --data on the
first run. Per-seed results go to <out>/seed<N>.json; the summary goes to <out>/summary.json and
<out>/summary.md. A full seed takes about 40 minutes on one CPU core.

Setup. 50 clients built from the four measured node profiles (PC1 to PC4, repeated), Dirichlet
(0.1) MNIST split, 10 clients per round, 100 rounds, the repo's MNISTCNN with FedAvg. The MNIST
test set is split once into 2,000 validation images (every learning signal) and 8,000 test images
(every reported accuracy). Time, energy and CO2 come from simulate_round_telemetry with +-10%
per-round speed jitter shared by all policies, slack cap margin 0.10 and minimum speed 0.4.
Accuracy is from real training; energy and CO2 are simulated.

Policies
- random10       standard FedAvg sampling of 10 clients per round.
- lowenergy10    the same 10 lowest-energy clients every round.
- oldQ           the repo's tabular Q-learner (state = training phase x accuracy bucket, action =
                 a whole subset). C(50,10) subsets cannot be tabulated, so its actions are 200
                 random subsets plus the fastest-10 and lowest-energy-10 sets.
- newQ           factored linear Q-learner that scores each client from [bias, predicted energy,
                 staleness, probe loss]; the top 10 train.
- newQ_cap       the same learner trained with the cap on and capped energy as its cost.
- sms_a05        SlackMatchedScheduler, alpha 0.5, V 5 (the proposed method).
- sms_a10        the same with alpha 1.0 (equal participation).
- sms_a05_flat   alpha 0.5 but clients priced without the cap (ablation); the cap is still on
                 when energy is measured.
Every policy is reported uncapped and capped at power-to-speed exponents 2.0, 2.64 and 3.0.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from fl_pipeline.clients import FederatedClient  # noqa: E402
from fl_pipeline.data import partition_dirichlet  # noqa: E402
from fl_pipeline.network_energy import simulate_round_telemetry  # noqa: E402
from fl_pipeline.rl_env import compute_gini  # noqa: E402
from fl_pipeline.schedulers import SlackMatchedScheduler  # noqa: E402

N, K = 50, 10
GAMMAS = [2.0, 2.64, 3.0]
G_SEL = 2.64
MARGIN, MIN_SPEED, JITTER = 0.10, 0.4, 0.10
BASE_TRAIN, GRID, AGG, COORD_W = 16.0, 0.675, 0.45, 30.0
EPOCHS, LR, BATCH = 1, 0.05, 32
PROFILES = {"PC1": (1.00, 20.53, 7.0, 0.30), "PC2": (1.10, 86.2, 9.0, 0.45),
            "PC3": (1.54, 209.4, 13.0, 0.60), "PC4": (1.35, 35.9, 11.0, 0.45)}
NAMES = ["PC1", "PC2", "PC3", "PC4"]
# Old Q-learner: the FederatedRLEnv reward weights and hyperparameters
ACC_W, LAT_W, CO2_W, FAIR_W, FLOOR = 15.0, 0.018, 0.32, 0.05, 0.78
Q_ALPHA, Q_GAMMA, EPS0, EPS_MIN = 0.24, 0.86, 0.80, 0.06
N_CAND = 200
# New factored Q-learner
NQ_LR, NQ_GAMMA, NQ_EPS0, NQ_EPS_RUN, PART_W = 0.02, 0.86, 0.5, 0.05, 0.10
PROBE = 128
# Slack-matched selection
SMS_V = 5.0
SMS_VARIANTS = {"sms_a05": (0.5, G_SEL), "sms_a10": (1.0, G_SEL), "sms_a05_flat": (0.5, None)}

POLICIES = ["random10", "lowenergy10", "oldQ", "newQ", "newQ_cap"] + list(SMS_VARIANTS)
METRICS = ["acc", "worst_acc", "bottom5_acc", "gini", "distinct", "co2_None", "co2_2.0",
           "co2_2.64", "co2_3.0", "time_None", "time_2.64"]
PAIRS = [("sms_a05", "random10"), ("sms_a05", "oldQ"), ("sms_a05", "newQ_cap"),
         ("sms_a05", "sms_a05_flat"), ("sms_a10", "random10"), ("newQ_cap", "random10"),
         ("oldQ", "random10")]


def make_clients() -> List[FederatedClient]:
    out = []
    for i in range(N):
        sp, act, idle, net = PROFILES[NAMES[i % 4]]
        out.append(FederatedClient(client_id=i, name=f"{NAMES[i % 4]}_{i}", ram_gb=16, gpu_vram_gb=0,
                                   relative_speed=sp, active_power_w=act, idle_power_w=idle,
                                   bandwidth_mbps=100.0, grid_kgco2_per_kwh=GRID,
                                   base_network_latency_s=net))
    return out


def run_seed(seed: int, data_root: str, rounds: int = 100, pre_eps: int = 16, pre_len: int = 25,
             policies: List[str] = None) -> Dict:
    """Run every policy for one seed and return its results."""
    import torch
    import torch.nn.functional as F
    import torchvision
    from fl_pipeline.torch_fl import MNISTCNN, fedavg_torch, train_client_torch

    policies = policies or POLICIES
    torch.set_num_threads(1)
    tr = torchvision.datasets.MNIST(data_root, train=True, download=True)
    te = torchvision.datasets.MNIST(data_root, train=False, download=True)
    xtr = (tr.data.float() / 255.0 - 0.1307) / 0.3081
    ytr = tr.targets.clone()
    xte_all = (te.data.float() / 255.0 - 0.1307) / 0.3081
    yte_all = te.targets.clone()
    perm = torch.as_tensor(np.random.default_rng(12345).permutation(len(yte_all)))
    xva, yva = xte_all[perm[:2000]], yte_all[perm[:2000]]
    xte, yte = xte_all[perm[2000:]], yte_all[perm[2000:]]

    clients = make_clients()
    parts_np = partition_dirichlet(np.arange(len(ytr)).reshape(-1, 1), ytr.numpy(), n_clients=N,
                                   alpha=0.1, min_samples_per_client=20, seed=seed)
    parts = [torch.as_tensor(p[0][:, 0], dtype=torch.long) for p in parts_np]
    sizes = np.array([len(p) for p in parts], float)
    hist = np.stack([np.bincount(ytr[p].numpy(), minlength=10) / len(p) for p in parts])
    prng = np.random.default_rng(777 + seed)
    probes = [p[torch.as_tensor(prng.permutation(len(p))[:PROBE])] for p in parts]

    # Predicted (jitter-free) per-client energy, the Q-learners' cost feature
    t_i = np.array([BASE_TRAIN / c.relative_speed for c in clients])
    t_ref = float(t_i.max())
    e_unc = np.array([(c.active_power_w * t_i[i] + c.idle_power_w * (t_ref - t_i[i])) / 3600
                      for i, c in enumerate(clients)])
    e_cap = []
    for i, c in enumerate(clients):
        f = max(MIN_SPEED, min(1.0, t_i[i] / (t_ref * (1 - MARGIN))))
        w = c.idle_power_w + (c.active_power_w - c.idle_power_w) * f ** G_SEL
        e_cap.append(w * t_i[i] / f / 3600)
    e_cap = np.array(e_cap)
    cost_unc, cost_cap = e_unc / e_unc.max(), e_cap / e_cap.max()

    def telem(sel, jit, gamma):
        pool = [clients[i] for i in sel]
        kw = dict(base_train_seconds=BASE_TRAIN, aggregation_seconds=AGG, coordinator_power_w=COORD_W,
                  coordinator_grid_kgco2_per_kwh=GRID, speed_multipliers=[jit[i] for i in sel])
        if gamma is not None:
            kw.update(slack_cap_exponent=gamma, slack_cap_margin=MARGIN, slack_cap_min_speed=MIN_SPEED)
        t = simulate_round_telemetry(pool, list(range(len(sel))), **kw)
        per = [t.per_client[j].co2_g + t.coordinator_co2_g / len(sel) for j in range(len(sel))]
        return t.total_co2_g, t.round_latency_s, per

    class FL:
        def __init__(self, torch_seed):
            torch.manual_seed(torch_seed)
            self.model = MNISTCNN()
            self.val_acc, self.val_loss = self.evaluate(xva, yva)

        def evaluate(self, x, y):
            self.model.eval()
            with torch.no_grad():
                lg = self.model(x)
                return float((lg.argmax(1) == y).float().mean()), float(F.cross_entropy(lg, y))

        def probe_losses(self):
            self.model.eval()
            with torch.no_grad():
                return np.array([float(F.cross_entropy(self.model(xtr[p]), ytr[p])) for p in probes])

        def step(self, sel):
            states, counts = [], []
            for i in sel:
                ix = parts[i][torch.randperm(len(parts[i]))]
                states.append(train_client_torch(self.model, xtr[ix], ytr[ix], epochs=EPOCHS, lr=LR,
                                                 batch_size=BATCH))
                counts.append(len(ix))
            agg, _ = fedavg_torch(states, counts)
            self.model.load_state_dict(agg)
            self.val_acc, self.val_loss = self.evaluate(xva, yva)

        def report(self):
            self.model.eval()
            with torch.no_grad():
                pred = self.model(xte).argmax(1)
            acc = float((pred == yte).float().mean())
            per_class = np.array([float((pred[yte == c] == c).float().mean()) for c in range(10)])
            return acc, hist @ per_class

    # Old tabular Q-learner
    crng = np.random.default_rng(5000 + seed)
    speed_key = [BASE_TRAIN / c.relative_speed + c.base_network_latency_s for c in clients]
    energy_key = [c.active_power_w * BASE_TRAIN / c.relative_speed for c in clients]
    fastest = tuple(sorted(np.argsort(speed_key, kind="stable")[:K].tolist()))
    lowest = tuple(sorted(np.argsort(energy_key, kind="stable")[:K].tolist()))
    cands = [tuple(sorted(crng.choice(N, size=K, replace=False).tolist())) for _ in range(N_CAND)]
    cands += [fastest, lowest]

    def disc(acc, r, max_rounds):
        phase = min(3, int(4 * r / max(1, max_rounds)))
        bucket = 0 if acc < 0.50 else 1 if acc < 0.68 else 2 if acc < 0.76 else 3 if acc < 0.81 else 4
        return phase, bucket

    class OldQ:
        def __init__(self):
            self.q = {}
            self.rng = np.random.default_rng(6000 + seed)

        def qv(self, s):
            return self.q.setdefault(s, np.zeros(len(cands)))

        def act(self, s, eps):
            if self.rng.random() < eps:
                return int(self.rng.integers(len(cands)))
            v = self.qv(s)
            return int(self.rng.choice(np.flatnonzero(v == v.max())))

        def greedy(self, s):
            return int(np.argmax(self.qv(s)))

    def old_reward(prev_acc, acc, lat, co2, gini_d):
        return (ACC_W * (acc - prev_acc) - LAT_W * lat - CO2_W * co2 - FAIR_W * gini_d
                - 0.6 * max(0.0, FLOOR - acc))

    # New factored Q-learner
    class NewQ:
        def __init__(self, capped):
            self.capped = capped
            self.cost = cost_cap if capped else cost_unc
            self.w = np.zeros(4)
            self.rng = np.random.default_rng(7000 + seed + (1 if capped else 0))

        def feats(self, last_sel, losses):
            stale = np.minimum(1.0, last_sel / 20.0)
            loss = np.minimum(3.0, losses / max(1e-8, losses.mean()))
            return np.column_stack([np.ones(N), self.cost, stale, loss])

        def choose(self, phi, eps):
            q = phi @ self.w
            order = list(np.argsort(-q + 1e-9 * self.rng.random(N)))
            sel = order[:K]
            for j in range(K):
                if self.rng.random() < eps:
                    rest = [i for i in range(N) if i not in sel]
                    sel[j] = int(self.rng.choice(rest))
            return tuple(sorted(int(i) for i in sel))

        def value(self, phi):
            return float(np.sort(phi @ self.w)[-K:].mean())

        def update(self, phi, sel, rewards, v_next, done):
            for i, r in zip(sel, rewards):
                y = r + (0.0 if done else NQ_GAMMA * v_next)
                self.w += NQ_LR * (y - phi[i] @ self.w) * phi[i]
            self.w = np.clip(self.w, -50, 50)

    def new_rewards(sel, loss_drop, per_co2, lat, counts):
        share = sizes[list(sel)] / sizes[list(sel)].sum()
        pbar = counts.mean()
        return [ACC_W * loss_drop * share[j] - CO2_W * per_co2[j] - LAT_W * lat / K
                + PART_W * (pbar - counts[i]) / (pbar + 1.0) for j, i in enumerate(sel)]

    def episode(policy, agent, n_rounds, eps, learn, seed_off, record=False, fixed_seq=None):
        fl = FL(10000 * seed + seed_off)
        jit_rng = np.random.default_rng(4000 + seed + seed_off)
        sel_rng = np.random.default_rng(3000 + seed)
        counts = np.zeros(N)
        last = np.full(N, 1e9)
        prev_gini = 0.0
        co2 = {str(g): 0.0 for g in [None] + GAMMAS}
        tim = {str(g): 0.0 for g in [None] + GAMMAS}
        seq, phi = [], None
        for r in range(n_rounds):
            jit = jit_rng.uniform(1 - JITTER, 1 + JITTER, size=N)
            if fixed_seq is not None:
                sel = fixed_seq[r]
            elif policy == "random10":
                sel = tuple(sorted(sel_rng.choice(N, size=K, replace=False).tolist()))
            elif policy == "lowenergy10":
                sel = lowest
            elif policy == "oldQ":
                s = disc(fl.val_acc, r, n_rounds)
                a = agent.act(s, eps) if learn else agent.greedy(s)
                sel = cands[a]
            else:
                phi = agent.feats(last, fl.probe_losses())
                sel = agent.choose(phi, eps)
            prev_acc, prev_loss = fl.val_acc, fl.val_loss
            fl.step(sel)
            for i in sel:
                counts[i] += 1
            last += 1
            last[list(sel)] = 0
            seq.append(sel)
            done = r == n_rounds - 1
            if record:
                for g in [None] + GAMMAS:
                    c, t, _ = telem(sel, jit, g)
                    co2[str(g)] += c
                    tim[str(g)] += t
            if policy == "oldQ" and learn:
                c, lat, _ = telem(sel, jit, None)
                gini = compute_gini(counts)
                rew = old_reward(prev_acc, fl.val_acc, lat, c, gini - prev_gini)
                prev_gini = gini
                s2 = disc(fl.val_acc, r + 1, n_rounds)
                tgt = rew + (0.0 if done else Q_GAMMA * float(np.max(agent.qv(s2))))
                agent.qv(s)[a] += Q_ALPHA * (tgt - agent.qv(s)[a])
            elif policy.startswith("newQ") and learn:
                c, lat, per = telem(sel, jit, G_SEL if agent.capped else None)
                rews = new_rewards(sel, prev_loss - fl.val_loss, per, lat,
                                   counts - np.isin(np.arange(N), sel))
                phi2 = agent.feats(last, fl.probe_losses()) if not done else phi
                agent.update(phi, sel, rews, agent.value(phi2), done)
        if not record:
            return None
        acc, client_acc = fl.report()
        return dict(acc=100 * acc, worst_acc=100 * float(client_acc.min()),
                    bottom5_acc=100 * float(np.sort(client_acc)[:5].mean()),
                    gini=compute_gini(counts), distinct=int((counts > 0).sum()),
                    **{f"co2_{k}": v for k, v in co2.items()}, **{f"time_{k}": v for k, v in tim.items()},
                    seq=[list(s) for s in seq])

    def pretrain(policy, agent):
        for ep in range(pre_eps):
            frac = ep / max(1, pre_eps)
            if policy == "oldQ":
                eps = max(EPS_MIN, EPS0 * (1 - frac))
            else:
                eps = max(NQ_EPS_RUN, NQ_EPS0 * (1 - frac))
            episode(policy, agent, pre_len, eps, True, seed_off=1 + ep)

    t0 = time.time()
    res = {}
    for pol in policies:
        if pol in ("random10", "lowenergy10"):
            res[pol] = episode(pol, None, rounds, 0.0, False, 0, record=True)
        elif pol == "oldQ":
            agent = OldQ()
            pretrain("oldQ", agent)
            res[pol] = episode("oldQ", agent, rounds, 0.0, False, 0, record=True)
            res[pol]["visited_states"] = len(agent.q)
        elif pol in ("newQ", "newQ_cap"):
            agent = NewQ(pol == "newQ_cap")
            pretrain(pol, agent)
            res[pol] = episode(pol, agent, rounds, NQ_EPS_RUN, True, 0, record=True)
            res[pol]["w_final"] = agent.w.tolist()
        elif pol in SMS_VARIANTS:
            alpha, cap = SMS_VARIANTS[pol]
            sched = SlackMatchedScheduler(k=K, alpha=alpha, tradeoff_v=SMS_V, base_train_seconds=BASE_TRAIN,
                                          aggregation_seconds=AGG, coordinator_power_w=COORD_W,
                                          coordinator_grid_kgco2_per_kwh=GRID, cap_exponent=cap,
                                          cap_margin=MARGIN, cap_min_speed=MIN_SPEED)
            sms_seq = [sched.select(clients, round_idx=r, k=K) for r in range(rounds)]
            res[pol] = episode(pol, None, rounds, 0.0, False, 0, record=True, fixed_seq=sms_seq)
        else:
            raise ValueError(f"unknown policy {pol}")
        print(f"seed {seed} {pol:13s} acc {res[pol]['acc']:5.2f} worst {res[pol]['worst_acc']:5.1f} "
              f"CO2 capped {res[pol]['co2_2.64']:6.1f} g [{time.time() - t0:.0f}s]", flush=True)
    meta = dict(rounds=rounds, pretrain_episodes=pre_eps, pretrain_len=pre_len, n_clients=N, per_round=K,
                dirichlet_alpha=0.1, dataset="MNIST, test split 2k val / 8k test", model="repo MNISTCNN",
                gammas=GAMMAS, select_gamma=G_SEL, margin=MARGIN, min_speed=MIN_SPEED, jitter=JITTER,
                sms_v=SMS_V, energy="simulated by simulate_round_telemetry")
    return dict(seed=seed, meta=meta, runs=res)


def ci95(vals) -> List[float]:
    v = np.asarray(vals, float)
    n = len(v)
    tc = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
          10: 2.262}.get(n, 1.96)
    h = tc * v.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]


def summarize(runs: List[Dict]) -> Dict:
    pols = [p for p in POLICIES if all(p in r["runs"] for r in runs)]
    summary = {p: {k: ci95([r["runs"][p][k] for r in runs]) for k in METRICS} for p in pols}
    paired = {}
    for a, b in PAIRS:
        if a not in pols or b not in pols:
            continue
        paired[f"{a} vs {b}"] = {
            "acc_diff": ci95([r["runs"][a]["acc"] - r["runs"][b]["acc"] for r in runs]),
            "worst_acc_diff": ci95([r["runs"][a]["worst_acc"] - r["runs"][b]["worst_acc"] for r in runs]),
            "co2_capped_pct": ci95([100 * (r["runs"][a]["co2_2.64"] / r["runs"][b]["co2_2.64"] - 1)
                                    for r in runs]),
        }
    return dict(meta=runs[0]["meta"], seeds=[r["seed"] for r in runs], summary=summary, paired=paired)


def to_markdown(s: Dict) -> str:
    lines = [f"# 50-client MNIST results ({len(s['seeds'])} seeds: {s['seeds']})", "",
             "Accuracy is from real training. Energy and CO2 are simulated, capped at exponent 2.64.", "",
             "| Policy | Accuracy % | Worst-client accuracy % | CO2 capped (g) | CO2 uncapped (g) | Gini |",
             "|---|---:|---:|---:|---:|---:|"]
    for p, row in s["summary"].items():
        lines.append(f"| {p} | {row['acc'][0]:.2f} | {row['worst_acc'][0]:.1f} | {row['co2_2.64'][0]:.1f} "
                     f"| {row['co2_None'][0]:.1f} | {row['gini'][0]:.2f} |")
    lines += ["", "Paired differences, mean [95% CI]:", "",
              "| Comparison | Accuracy (points) | Worst-client (points) | CO2 capped (%) |", "|---|---|---|---|"]
    for k, d in s["paired"].items():
        f = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731
        lines.append(f"| {k} | {f(d['acc_diff'])} | {f(d['worst_acc_diff'])} | {f(d['co2_capped_pct'])} |")
    return "\n".join(lines) + "\n"


def parse_seeds(text: str) -> List[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _worker(args):
    seed, data, out, rounds, pre_eps, pre_len, policies = args
    res = run_seed(seed, data, rounds, pre_eps, pre_len, policies)
    with open(os.path.join(out, f"seed{seed}.json"), "w") as fh:
        json.dump(res, fh)
    return seed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default="0-7", help="e.g. 0-7 or 0,2,5")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--data", default=os.path.join(REPO, "data", "mnist"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "ccgrid50"))
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--pretrain-episodes", type=int, default=16)
    ap.add_argument("--pretrain-length", type=int, default=25)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--quick", action="store_true", help="2 seeds, 5 rounds, 1 short pretraining episode")
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.rounds, a.pretrain_episodes, a.pretrain_length = "0-1", 5, 1, 3
        a.out = a.out + "_quick"
    seeds = parse_seeds(a.seeds)
    policies = [p for p in a.policies.split(",") if p]
    os.makedirs(a.out, exist_ok=True)
    if not a.merge_only:
        jobs = [(s, a.data, a.out, a.rounds, a.pretrain_episodes, a.pretrain_length, policies) for s in seeds]
        if a.workers > 1 and len(jobs) > 1:
            import torchvision  # download once before the workers start
            torchvision.datasets.MNIST(a.data, train=True, download=True)
            torchvision.datasets.MNIST(a.data, train=False, download=True)
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                for s in ex.map(_worker, jobs):
                    print(f"seed {s} saved", flush=True)
        else:
            for j in jobs:
                _worker(j)
    runs = []
    for s in seeds:
        with open(os.path.join(a.out, f"seed{s}.json")) as fh:
            runs.append(json.load(fh))
    summ = summarize(runs)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    md = to_markdown(summ)
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write(md)
    print(md)
    return summ


if __name__ == "__main__":
    main()
