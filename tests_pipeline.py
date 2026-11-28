"""Comprehensive unit and integration test suite for the 8-layer fl_pipeline package.

Run: .venv/bin/python tests_pipeline.py
"""
from __future__ import annotations

import os
import tempfile
import unittest
import numpy as np

from fl_pipeline import (
    CarbonIntensityTrace,
    ClientCarbonSchedule,
    FairnessGiniScheduler,
    FastestClientScheduler,
    FederatedClient,
    FederatedRLEnv,
    LowestCarbonScheduler,
    MORLSweepPoint,
    RandomScheduler,
    RoundRobinScheduler,
    SlackMatchedScheduler,
    TabularQLearningScheduler,
    WeightedHeuristicScheduler,
    build_clients_from_telemetry,
    class_distribution,
    compute_aggregation_weights,
    compute_gini,
    default_clients_from_config,
    evaluate_accuracy,
    extract_pareto_frontier,
    fedavg_aggregate,
    load_calibrated_telemetry_csv,
    make_federated_dataset,
    make_federated_splits,
    morl_scalarization_sweep,
    partition_dirichlet,
    partition_iid,
    run_fedavg_round,
    run_pipeline_experiment,
    simulate_round_telemetry,
    softmax_probs,
)
from fl_pipeline.carbon_intensity import synthetic_region_traces
from fl_pipeline.multiseed import compute_hypervolume_2d, run_multiseed_experiment
from fl_pipeline.torch_fl import (
    DQNScheduler,
    MNISTCNN,
    MNISTMLP,
    eval_torch,
    fedavg_torch,
    load_mnist_partitions,
    train_client_torch,
)


class TestPipelineLayers(unittest.TestCase):
    """Unit and integration tests across all 8 layers of fl_pipeline."""

    # --- Layer 1: Data Partitioning ---
    def test_layer1_iid_and_dirichlet_partitions(self) -> None:
        parts_iid, test_iid = make_federated_dataset(
            n_clients=4, mode="iid", n_train=800, n_test=400, seed=42
        )
        self.assertEqual(len(parts_iid), 4)
        self.assertEqual(sum(len(y) for _, y in parts_iid), 800)
        self.assertTrue(all(len(y) == 200 for _, y in parts_iid))
        self.assertEqual(len(test_iid[1]), 400)

        # Dirichlet non-IID: reproducibility, no empty partitions, sample conservation
        parts_d1, _ = make_federated_dataset(
            n_clients=4, mode="dirichlet", alpha=0.2, n_train=800, min_samples_per_client=20, seed=42
        )
        parts_d2, _ = make_federated_dataset(
            n_clients=4, mode="dirichlet", alpha=0.2, n_train=800, min_samples_per_client=20, seed=42
        )
        self.assertEqual(sum(len(y) for _, y in parts_d1), 800)
        for (x1, y1), (x2, y2) in zip(parts_d1, parts_d2):
            self.assertGreaterEqual(len(y1), 20)
            np.testing.assert_array_equal(x1, x2)
            np.testing.assert_array_equal(y1, y2)

        # Lower alpha should create higher label skew than high alpha
        parts_high_alpha, _ = make_federated_dataset(
            n_clients=4, mode="dirichlet", alpha=50.0, n_train=800, seed=42
        )
        dist_low = class_distribution(parts_d1)
        dist_high = class_distribution(parts_high_alpha)
        prop_low = dist_low / dist_low.sum(axis=1, keepdims=True)
        prop_high = dist_high / dist_high.sum(axis=1, keepdims=True)
        self.assertGreater(float(np.std(prop_low)), float(np.std(prop_high)))

    # --- Layer 2: Client Profiles & Local Softmax Training ---
    def test_layer2_clients_and_local_training(self) -> None:
        parts, _ = make_federated_dataset(n_clients=4, mode="iid", n_train=400, seed=42)
        clients = default_clients_from_config(partitions=parts)
        self.assertEqual(len(clients), 4)
        self.assertAlmostEqual(clients[0].active_power_w, 20.5263158, places=5)
        self.assertEqual(clients[0].ram_gb, 8)
        self.assertEqual(clients[2].gpu_vram_gb, 8)

        probs = softmax_probs(np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]]))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(2), atol=1e-8)

        w0 = np.zeros((3, 3), dtype=float)
        res = clients[0].train_local(w0, epochs=4, lr=0.25)
        self.assertEqual(res.num_samples, len(parts[0][1]))
        self.assertLess(res.final_loss, res.initial_loss)
        self.assertFalse(np.allclose(res.weights, w0))

    # --- Layer 3: Parallel Latency, Energy & Per-Client Carbon ---
    def test_layer3_parallel_latency_and_per_client_carbon(self) -> None:
        clients = default_clients_from_config()
        # Select PC1 (0) and PC3 (2) with zero payload and unit multipliers
        tel = simulate_round_telemetry(
            clients,
            selected_ids=(0, 2),
            base_train_seconds=16.0,
            aggregation_seconds=0.45,
            coordinator_power_w=30.0,
            payload_mb=0.0,
        )
        # PC1 total = 16.0/1.0 + 0.30 = 16.30s; PC3 total = 16.0/1.8 + 0.60 = 9.4889s
        expected_round_s = max(16.0 / 1.0 + 0.30, 16.0 / 1.8 + 0.60) + 0.45
        self.assertAlmostEqual(tel.round_latency_s, expected_round_s, places=6)
        self.assertAlmostEqual(
            tel.total_wh, tel.coordinator_wh + tel.total_active_wh + tel.total_idle_wh, places=8
        )
        # Unselected client PC2 (1) has 0 active_wh and idle_s == round_latency_s
        self.assertAlmostEqual(tel.per_client[1].active_wh, 0.0, places=8)
        self.assertAlmostEqual(tel.per_client[1].idle_s, expected_round_s, places=8)

        # Per-client carbon intensity test: E_kWh * CI * 1000 == co2_g
        tel_low = simulate_round_telemetry(
            clients, selected_ids=(0, 2), grid_overrides=[0.15, 0.5, 0.20, 0.5]
        )
        tel_high = simulate_round_telemetry(
            clients, selected_ids=(0, 2), grid_overrides=[0.90, 0.5, 0.85, 0.5]
        )
        self.assertLess(tel_low.total_co2_g, tel_high.total_co2_g)
        for cid, c_tel in tel_low.per_client.items():
            self.assertAlmostEqual(
                c_tel.total_kwh * c_tel.grid_kgco2_per_kwh * 1000.0, c_tel.co2_g, places=8
            )

    # --- Layer 4: Sample-Weighted FedAvg Aggregation ---
    def test_layer4_fedavg_weighted_aggregation(self) -> None:
        w = compute_aggregation_weights([100, 300, 600])
        np.testing.assert_allclose(w, np.array([0.1, 0.3, 0.6]), atol=1e-9)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=9)

        m1 = np.ones((3, 3)) * 2.0
        m2 = np.ones((3, 3)) * 6.0
        agg, norm_w = fedavg_aggregate([m1, m2], [100, 300])
        np.testing.assert_allclose(norm_w, np.array([0.25, 0.75]), atol=1e-9)
        np.testing.assert_allclose(agg, np.ones((3, 3)) * 5.0, atol=1e-9)

        parts, test_data = make_federated_dataset(n_clients=4, mode="iid", seed=42)
        clients = default_clients_from_config(partitions=parts)
        w0 = np.zeros((3, 3), dtype=float)
        w1, agg_w, results = run_fedavg_round(w0, clients, selected_ids=(0, 1, 2, 3), epochs=3)
        self.assertAlmostEqual(float(agg_w.sum()), 1.0, places=9)
        self.assertEqual(len(results), 4)
        self.assertGreater(evaluate_accuracy(w1, test_data), evaluate_accuracy(w0, test_data))

    # --- Layer 5: Schedulers & MORL Sweep ---
    def test_layer5_all_schedulers_and_pareto(self) -> None:
        parts, test_data = make_federated_dataset(n_clients=4, mode="dirichlet", alpha=0.5, seed=42)
        clients = default_clients_from_config(partitions=parts)

        fastest = FastestClientScheduler(k=2)
        # PC3 (idx 2, speed 1.8) and PC4 (idx 3, speed 1.35) are the fastest
        self.assertEqual(fastest.select(clients), (2, 3))

        lowest_co2 = LowestCarbonScheduler(k=2)
        # PC1 (idx 0, 20.53W) and PC4 (idx 3, 35.92W) have the lowest active energy/CO2 per round
        self.assertEqual(lowest_co2.select(clients), (0, 3))

        rr = RoundRobinScheduler(k=2)
        self.assertEqual(rr.select(clients, round_idx=0), (0, 1))
        self.assertEqual(rr.select(clients, round_idx=1), (2, 3))

        rnd = RandomScheduler(k=2, seed=42)
        sel_rnd = rnd.select(clients, round_idx=0)
        self.assertEqual(len(sel_rnd), 2)

        wh = WeightedHeuristicScheduler(k=2)
        self.assertEqual(len(wh.select(clients)), 2)

        fg = FairnessGiniScheduler(k=2)
        counts = np.zeros(4, dtype=int)
        for r in range(8):
            chosen = fg.select(clients, round_idx=r, participation_counts=counts)
            for i in chosen:
                counts[i] += 1
        self.assertLess(compute_gini(counts), 0.15)

        pts = [
            MORLSweepPoint("Dom", 1, 1, 1, 0, final_accuracy=0.70, total_latency_s=200, total_wh=5, total_co2_g=4.0, participation_gini=0.2),
            MORLSweepPoint("OptA", 1, 1, 1, 0, final_accuracy=0.82, total_latency_s=180, total_wh=4, total_co2_g=3.5, participation_gini=0.1),
            MORLSweepPoint("OptB", 1, 1, 1, 0, final_accuracy=0.76, total_latency_s=150, total_wh=3, total_co2_g=2.8, participation_gini=0.1),
        ]
        frontier = extract_pareto_frontier(pts)
        self.assertEqual([p.preference_name for p in frontier], ["OptA", "OptB"])

    # --- Layer 6: FederatedRLEnv ---
    def test_slack_matched_scheduler(self) -> None:
        parts, _ = make_federated_dataset(n_clients=4, mode="dirichlet", alpha=0.5, seed=42)
        base = default_clients_from_config(partitions=parts)
        # 20 clients cycling through the four configured node profiles
        clients = [
            FederatedClient(
                client_id=i, name=f"{base[i % 4].name}_{i}", ram_gb=16, gpu_vram_gb=0,
                relative_speed=base[i % 4].relative_speed, active_power_w=base[i % 4].active_power_w,
                idle_power_w=base[i % 4].idle_power_w, bandwidth_mbps=100.0,
                grid_kgco2_per_kwh=base[i % 4].grid_kgco2_per_kwh,
                base_network_latency_s=base[i % 4].base_network_latency_s,
            )
            for i in range(20)
        ]
        sms = SlackMatchedScheduler(k=4, alpha=0.5, tradeoff_v=5.0)
        counts = np.zeros(20, dtype=int)
        rounds = 200
        for r in range(rounds):
            sel = sms.select(clients, round_idx=r)
            self.assertEqual(len(sel), 4)
            self.assertEqual(len(set(sel)), 4)
            self.assertTrue(all(0 <= i < 20 for i in sel))
            counts[list(sel)] += 1
        # Lyapunov guarantee: every client gets at least alpha * k / n of the rounds, minus a backlog
        floor = 0.5 * 4 / 20 * rounds
        self.assertGreaterEqual(int(counts.min()), int(floor) - 10)
        # with alpha=1 participation is nearly equal
        eq = SlackMatchedScheduler(k=4, alpha=1.0, tradeoff_v=5.0)
        eq_counts = np.zeros(20, dtype=int)
        for r in range(rounds):
            eq_counts[list(eq.select(clients, round_idx=r))] += 1
        self.assertLess(compute_gini(eq_counts), 0.1)
        # round_idx 0 resets the queues
        sms.select(clients, round_idx=0)
        self.assertLessEqual(float(np.max(sms.queues)), 0.5 * 4 / 20 + 1e-9)

        # Pricing matches the energy model with no jitter, capped and uncapped
        mixed = (0, 1, 2, 3)
        capped = simulate_round_telemetry(
            [clients[i] for i in mixed], list(range(4)), speed_multipliers=[1.0] * 4,
            slack_cap_exponent=2.64, slack_cap_margin=0.10, slack_cap_min_speed=0.4,
        )
        self.assertAlmostEqual(sms.predict_round_co2_g(clients, mixed), capped.total_co2_g, places=6)
        flat = SlackMatchedScheduler(k=4, cap_exponent=None)
        uncapped = simulate_round_telemetry(
            [clients[i] for i in mixed], list(range(4)), speed_multipliers=[1.0] * 4
        )
        self.assertAlmostEqual(flat.predict_round_co2_g(clients, mixed), uncapped.total_co2_g, places=6)
        self.assertLess(capped.total_co2_g, uncapped.total_co2_g)

        # alpha=0 with a carbon-only objective picks the cheapest feasible round, which beats
        # pricing every client with the uncapped model
        greedy = SlackMatchedScheduler(k=4, alpha=0.0, tradeoff_v=1.0)
        flat_greedy = SlackMatchedScheduler(k=4, alpha=0.0, tradeoff_v=1.0, cap_exponent=None)
        g_sel = greedy.select(clients, round_idx=0)
        f_sel = flat_greedy.select(clients, round_idx=0)
        self.assertLessEqual(
            greedy.predict_round_co2_g(clients, g_sel), greedy.predict_round_co2_g(clients, f_sel) + 1e-12
        )
        with self.assertRaises(ValueError):
            SlackMatchedScheduler(alpha=1.5)

    def test_slack_matched_online_timing(self) -> None:
        base = default_clients_from_config()
        clients = [
            FederatedClient(
                client_id=i, name=f"{base[i % 4].name}_{i}", ram_gb=16, gpu_vram_gb=0,
                relative_speed=base[i % 4].relative_speed, active_power_w=base[i % 4].active_power_w,
                idle_power_w=base[i % 4].idle_power_w, bandwidth_mbps=100.0,
                grid_kgco2_per_kwh=base[i % 4].grid_kgco2_per_kwh,
                base_network_latency_s=base[i % 4].base_network_latency_s,
            )
            for i in range(8)
        ]
        nominal = np.array([16.0 / c.relative_speed for c in clients])
        # caps from predicted times equal to the profiles match the default; cap_fraction is recorded
        ids = [0, 2, 5, 7]
        mult = [1.0, 1.3, 0.9, 1.0]
        kw = dict(speed_multipliers=mult, slack_cap_exponent=2.64, slack_cap_margin=0.1)
        sub = [clients[i] for i in ids]
        default = simulate_round_telemetry(sub, list(range(4)), **kw)
        same = simulate_round_telemetry(sub, list(range(4)), slack_cap_predicted_train_s=nominal[ids], **kw)
        self.assertAlmostEqual(default.total_co2_g, same.total_co2_g, places=9)
        for j in range(4):
            rec = default.per_client[j]
            self.assertLessEqual(rec.cap_fraction, 1.0)
            self.assertAlmostEqual(rec.t_train_s * rec.cap_fraction, nominal[ids[j]] * mult[j], places=9)
        self.assertLess(min(default.per_client[j].cap_fraction for j in range(4)), 1.0)

        # off by default: observe changes nothing
        fixed = SlackMatchedScheduler(k=4)
        fixed.observe(default, sub)
        np.testing.assert_allclose(fixed.predicted_train_seconds(clients), nominal)

        # online: a client that is really 2x slower than its profile is learned within a few rounds
        online = SlackMatchedScheduler(k=4, online_timing=True, timing_smoothing=0.5)
        np.testing.assert_allclose(online.predicted_train_seconds(clients), nominal)
        slow = 0
        for r in range(12):
            sel = sorted(set(online.select(clients, round_idx=r)) | {slow})[:5]
            m = [2.0 if i == slow else 1.0 for i in sel]
            pred = online.predicted_train_seconds(clients)[sel]
            tel = simulate_round_telemetry(
                [clients[i] for i in sel], list(range(len(sel))), speed_multipliers=m,
                slack_cap_exponent=2.64, slack_cap_margin=0.1, slack_cap_predicted_train_s=pred,
            )
            online.observe(tel, clients)  # records are keyed 0..k-1 and mapped back by client_id
        est = online.predicted_train_seconds(clients)
        self.assertAlmostEqual(est[slow] / nominal[slow], 2.0, delta=0.01)
        others = [i for i in range(8) if i != slow and est[i] != nominal[i]]
        for i in others:
            self.assertAlmostEqual(est[i] / nominal[i], 1.0, delta=0.01)
        # pricing now uses the learned times
        self.assertNotAlmostEqual(
            online.predict_round_co2_g(clients, (0, 1, 2, 3)), fixed.predict_round_co2_g(clients, (0, 1, 2, 3)),
            places=3,
        )
        online.reset_timing()
        np.testing.assert_allclose(online.predicted_train_seconds(clients), nominal)
        with self.assertRaises(ValueError):
            SlackMatchedScheduler(online_timing=True, timing_smoothing=0.0)

    def test_carbon_intensity_traces_and_live_pricing(self) -> None:
        tr = CarbonIntensityTrace("x", [0.2, 0.4, 0.6])
        self.assertAlmostEqual(tr.at(0), 0.2)
        self.assertAlmostEqual(tr.at(1800), 0.3)  # halfway between hour 0 and hour 1
        self.assertAlmostEqual(tr.at(2.5 * 3600), 0.4)  # wraps from the last hour to the first
        self.assertAlmostEqual(tr.at(3 * 3600), 0.2)
        self.assertAlmostEqual(tr.mean(), 0.4)
        with self.assertRaises(ValueError):
            CarbonIntensityTrace("bad", [0.1, -0.2])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ci.csv")
            with open(path, "w") as fh:
                fh.write("timestamp,carbon_intensity\n2026-01-01T00,250\n2026-01-01T01,150\n")
            loaded = CarbonIntensityTrace.from_csv(path, grams=True)
            self.assertEqual(loaded.hours, 2)
            self.assertAlmostEqual(loaded.at(0), 0.25)
        regions = synthetic_region_traces()
        self.assertEqual(set(regions), {"coal_heavy", "solar_heavy", "wind_heavy", "hydro"})
        self.assertTrue(all(r.provenance == "SYNTHETIC_ILLUSTRATIVE" for r in regions.values()))
        solar = regions["solar_heavy"]
        self.assertLess(solar.at(12 * 3600), solar.at(0))  # cleaner at noon than at midnight
        sched = ClientCarbonSchedule([tr, solar], start_offset_s=3600)
        np.testing.assert_allclose(sched.intensities(0), [0.4, solar.at(3600)])
        np.testing.assert_allclose(sched.means(), [0.4, solar.mean()])

        base = default_clients_from_config()
        clients = [
            FederatedClient(
                client_id=i, name=f"c{i}", ram_gb=16, gpu_vram_gb=0, relative_speed=base[i % 4].relative_speed,
                active_power_w=base[i % 4].active_power_w, idle_power_w=base[i % 4].idle_power_w,
                bandwidth_mbps=100.0, grid_kgco2_per_kwh=0.675,
                base_network_latency_s=base[i % 4].base_network_latency_s,
            )
            for i in range(8)
        ]
        sms = SlackMatchedScheduler(k=2, alpha=0.0)
        # prices follow grid_now and match the energy model with the same overrides
        grid = np.full(8, 0.675)
        grid[[1, 5]] = 0.01
        sel = (1, 5)
        tel = simulate_round_telemetry(
            [clients[i] for i in sel], [0, 1], speed_multipliers=[1.0, 1.0], grid_overrides=grid[list(sel)],
            slack_cap_exponent=2.64, slack_cap_margin=0.1,
        )
        self.assertAlmostEqual(sms.predict_round_co2_g(clients, sel, grid_now=grid), tel.total_co2_g, places=6)
        # with fairness off, the two near-zero-carbon clients win once grid_now says so
        self.assertEqual(sms.select(clients, round_idx=0, grid_now=grid), (1, 5))
        self.assertNotEqual(sms.select(clients, round_idx=0), (1, 5))
        with self.assertRaises(ValueError):
            sms.select(clients, round_idx=0, grid_now=[0.1, 0.2])

    def test_layer6_rl_environment_and_constraints(self) -> None:
        parts, test_data = make_federated_dataset(n_clients=4, mode="dirichlet", alpha=0.5, seed=42)
        clients = default_clients_from_config(partitions=parts)
        env = FederatedRLEnv(
            clients=clients,
            test_data=test_data,
            max_rounds=5,
            latency_budget_s=20.0,
            carbon_budget_g=0.5,
            seed=42,
        )
        obs = env.reset()
        self.assertEqual(obs.shape, (3 + 3 * 4,))
        self.assertEqual(len(env.actions), 11)

        with self.assertRaises(ValueError):
            env.validate_action(99)
        with self.assertRaises(ValueError):
            env.validate_action((0, 0))

        next_obs, rew, done, info = env.step((0, 2))
        self.assertEqual(next_obs.shape, obs.shape)
        self.assertIsInstance(rew, float)
        self.assertFalse(done)
        self.assertEqual(info["vector_reward"].shape, (4,))
        self.assertIn("latency_budget_exceeded", info["constraints"])

        # Step until done and verify TabularQLearning trains cleanly
        q_sched = TabularQLearningScheduler(env.actions, seed=42)
        q_sched.train(env, episodes=10)
        self.assertGreater(len(q_sched.q_table), 0)

    def _small_env(self, max_rounds: int = 3, **kwargs: object) -> FederatedRLEnv:
        parts, test_data = make_federated_dataset(n_clients=4, mode="dirichlet", alpha=0.5, seed=42)
        clients = default_clients_from_config(partitions=parts)
        for c in clients:
            c.availability = 1.0
        env = FederatedRLEnv(clients=clients, test_data=test_data, max_rounds=max_rounds, seed=42, **kwargs)
        env.reset()
        return env

    def test_availability_skips_unavailable_clients_before_training(self) -> None:
        env = self._small_env()
        env.clients[1].availability = 0.0
        _, _, _, info = env.step((0, 1))
        self.assertEqual(info["selected_ids"], (0, 1))
        self.assertEqual(info["skipped_ids"], (1,))
        self.assertEqual(info["trained_ids"], (0,))
        self.assertEqual(int(env.participation_counts[1]), 0)
        self.assertEqual(int(env.participation_counts[0]), 1)
        self.assertTrue(info["constraints"]["unavailable_selected"])

    def test_all_unavailable_round_keeps_weights_and_costs_aggregation_only(self) -> None:
        env = self._small_env()
        env.clients[0].availability = 0.0
        env.clients[1].availability = 0.0
        before = env.weights.copy()
        _, _, _, info = env.step((0, 1))
        self.assertTrue(np.array_equal(env.weights, before))
        self.assertEqual(info["trained_ids"], ())
        self.assertEqual(info["local_results"], [])
        self.assertAlmostEqual(info["round_latency_s"], env.aggregation_seconds)

    def test_fairness_penalty_uses_gini_delta(self) -> None:
        env = self._small_env()
        env.step((0,))
        prev = compute_gini(env.participation_counts)
        _, _, _, info = env.step((1,))
        now = compute_gini(env.participation_counts)
        self.assertNotAlmostEqual(now, prev)  # ensure the delta is non-trivial
        self.assertAlmostEqual(info["gini_delta"], now - prev)
        self.assertAlmostEqual(info["reward_components"]["neg_gini"], -info["gini_delta"])
        self.assertAlmostEqual(info["participation_gini"], now)

    def test_morl_sweep_restores_scalarization_weights(self) -> None:
        env = self._small_env()
        before = (env.accuracy_weight, env.latency_weight, env.carbon_weight, env.fairness_weight)
        morl_scalarization_sweep(env, episodes=1)
        after = (env.accuracy_weight, env.latency_weight, env.carbon_weight, env.fairness_weight)
        self.assertEqual(before, after)

    def test_measure_train_time_flag_controls_scale_reporting(self) -> None:
        env_off = self._small_env()
        _, _, _, info_off = env_off.step((0, 1))
        self.assertEqual(info_off["measured_train_scale"], {})

        env_on = self._small_env(measure_train_time=True)
        _, _, _, info_on = env_on.step((0, 1))
        self.assertEqual(set(info_on["measured_train_scale"]), {0, 1})
        for scale in info_on["measured_train_scale"].values():
            self.assertTrue(0.5 <= scale <= 2.0)

    # --- Layer 7 & 8: Calibrated Telemetry CSV + End-to-End Experiment ---
    def test_layer7_8_calibrated_telemetry_and_end_to_end_runner(self) -> None:
        rows, summary = load_calibrated_telemetry_csv()
        self.assertEqual(len(rows), 10000)
        self.assertEqual(set(summary.keys()), {"PC1", "PC2", "PC3", "PC4"})

        cal_clients = build_clients_from_telemetry()
        self.assertEqual(len(cal_clients), 4)
        self.assertEqual(cal_clients[0].provenance, "SYNTHETIC_CALIBRATED_FROM_PC1_METER")
        self.assertAlmostEqual(cal_clients[0].active_power_w, 20.526, delta=0.25)

        exp = run_pipeline_experiment(
            mode="dirichlet",
            alpha=0.5,
            rounds=6,
            q_episodes=12,
            morl_episodes=8,
            use_calibrated_telemetry=True,
            seed=42,
        )
        self.assertEqual(len(exp["policies"]), 8)
        self.assertIn("SlackMatched", [p.policy_name for p in exp["policies"]])
        self.assertGreaterEqual(len(exp["pareto_policies"]), 1)
        self.assertEqual(len(exp["morl_sweep"]), 5)
        self.assertGreaterEqual(len(exp["pareto_morl"]), 1)

    # --- PyTorch MNIST Models & FedAvg Aggregation ---
    def test_torch_mnist_models_and_fedavg_weights(self) -> None:
        partitions, (x_test, y_test), provenance = load_mnist_partitions(
            n_clients=4,
            mode="dirichlet",
            alpha=0.5,
            seed=42,
            max_train_samples=320,
            max_test_samples=80,
        )
        self.assertEqual(len(partitions), 4)
        self.assertTrue(all(len(yi) > 0 for _, yi in partitions))
        self.assertIn(provenance, ("TORCHVISION_MNIST", "SYNTHETIC_28x28_FALLBACK"))

        for model_cls in (MNISTMLP, MNISTCNN):
            model = model_cls()
            logits = model(x_test[:8])
            self.assertEqual(tuple(logits.shape), (8, 10))

            client_states = []
            sample_counts = []
            for xi, yi in partitions[:3]:
                state = train_client_torch(model, xi, yi, epochs=1, lr=0.05)
                client_states.append(state)
                sample_counts.append(len(yi))

            agg_state, norm_weights = fedavg_torch(client_states, sample_counts)
            self.assertAlmostEqual(float(np.sum(norm_weights)), 1.0, places=7)
            expected_w = np.asarray(sample_counts, dtype=float) / float(sum(sample_counts))
            np.testing.assert_allclose(norm_weights, expected_w, atol=1e-7)

            model.load_state_dict(agg_state)
            acc = eval_torch(model, x_test, y_test)
            self.assertGreaterEqual(float(acc), 0.0)
            self.assertLessEqual(float(acc), 1.0)

    # --- PyTorch DQN Scheduler Action Validity & Training Step ---
    def test_dqn_scheduler_action_validity_and_train_step(self) -> None:
        parts, test_data = make_federated_dataset(n_clients=4, mode="dirichlet", alpha=0.5, seed=42)
        clients = default_clients_from_config(partitions=parts)
        env = FederatedRLEnv(clients=clients, test_data=test_data, max_rounds=5, seed=42)
        obs = env.reset(seed=42)

        dqn = DQNScheduler(obs_dim=15, actions=env.actions, seed=42, batch_size=4)
        for eps in (0.0, 0.5, 1.0):
            act = dqn.select(obs, epsilon=eps)
            idx, validated = env.validate_action(act)
            self.assertGreaterEqual(idx, 0)
            self.assertEqual(act, validated)

        act_from_clients = dqn.select(
            env.clients,
            round_idx=0,
            participation_counts=env.participation_counts,
            acc=env.current_acc,
            max_rounds=env.max_rounds,
        )
        self.assertIn(act_from_clients, env.actions)

        next_obs, reward, done, _ = env.step(act_from_clients)
        loss = dqn.train_step(obs, act_from_clients, reward, next_obs, done)
        self.assertIsInstance(loss, float)
        self.assertGreaterEqual(loss, 0.0)
        self.assertEqual(len(dqn.replay_buffer), 1)
        self.assertEqual(dqn.train_steps, 1)

        ep_losses = dqn.train(env, episodes=3)
        self.assertEqual(len(ep_losses), 3)
        self.assertTrue(all(np.isfinite(l) and l >= 0.0 for l in ep_losses))

    # --- 2D Pareto Hypervolume Dominance Sanity ---
    def test_compute_hypervolume_2d_dominance_sanity(self) -> None:
        ref = (5.0, 0.20)
        self.assertEqual(compute_hypervolume_2d([], ref), 0.0)
        self.assertEqual(compute_hypervolume_2d([(5.5, 0.80), (3.0, 0.10)], ref), 0.0)

        # Single point: (co2=2.0, acc=0.80) -> (5.0 - 2.0) * (0.80 - 0.20) = 1.80
        hv_single = compute_hypervolume_2d([(2.0, 0.80)], ref)
        self.assertAlmostEqual(hv_single, 1.80, places=8)

        # Adding a dominated point (higher CO2=3.5, lower acc=0.65) must not change hypervolume
        hv_with_dominated = compute_hypervolume_2d([(2.0, 0.80), (3.5, 0.65)], ref)
        self.assertAlmostEqual(hv_with_dominated, hv_single, places=8)

        # Adding a non-dominated tradeoff point (higher CO2=3.0, higher acc=0.90) increases HV
        hv_tradeoff = compute_hypervolume_2d([(2.0, 0.80), (3.0, 0.90)], ref)
        self.assertAlmostEqual(hv_tradeoff, 1.80 + (5.0 - 3.0) * (0.90 - 0.80), places=8)
        self.assertGreater(hv_tradeoff, hv_single)

        # Strictly dominating point (lower CO2=1.5, higher acc=0.85) yields strictly greater HV
        hv_dominating = compute_hypervolume_2d([(1.5, 0.85)], ref)
        self.assertGreater(hv_dominating, hv_single)

    # --- Multi-Seed Experiment Mean/Std & Hypervolume Output ---
    def test_run_multiseed_experiment_mean_std_output(self) -> None:
        res = run_multiseed_experiment(
            seeds=(42, 43, 44),
            mode="dirichlet",
            alpha=0.5,
            rounds=6,
            q_episodes=8,
            include_dqn=True,
        )
        self.assertEqual(len(res["policies"]), 9)
        self.assertIn("DQN", res["policies"])
        self.assertIn("SlackMatched", res["policies"])
        self.assertEqual(len(res["ref_point"]), 2)
        self.assertGreater(res["hypervolume"], 0.0)
        self.assertEqual(len(res["per_seed_hypervolumes"]), 3)

        metrics = ("final_accuracy", "total_latency_s", "total_co2_g", "participation_gini")
        for policy_name, pstats in res["policies"].items():
            self.assertEqual(pstats["n_seeds"], 3)
            for m in metrics:
                self.assertIn("mean", pstats[m])
                self.assertIn("std", pstats[m])
                self.assertEqual(len(pstats[m]["values"]), 3)
                self.assertTrue(np.isfinite(pstats[f"{m}_mean"]))
                self.assertGreaterEqual(pstats[f"{m}_std"], 0.0)
                self.assertAlmostEqual(
                    pstats[f"{m}_mean"],
                    float(np.mean(pstats[m]["values"])),
                    places=8,
                    msg=f"Mean mismatch for {policy_name}.{m}",
                )
                self.assertAlmostEqual(
                    pstats[f"{m}_std"],
                    float(np.std(pstats[m]["values"])),
                    places=8,
                    msg=f"Std mismatch for {policy_name}.{m}",
                )


class TestValidationSplit(unittest.TestCase):
    """RL state/reward use validation; reported accuracy uses test only."""

    def _env(self, data_seed: int = 42, **kwargs: object) -> FederatedRLEnv:
        parts, val, test = make_federated_splits(seed=data_seed)
        clients = default_clients_from_config(partitions=parts)
        return FederatedRLEnv(
            clients=clients, test_data=test, max_rounds=3, seed=42, **kwargs
        )

    def test_splits_have_expected_shapes_and_distinct_validation(self) -> None:
        parts, val, test = make_federated_splits(seed=42)
        self.assertEqual(len(parts), 4)
        self.assertEqual(sum(len(y) for _, y in parts), 1000)
        self.assertEqual(len(val[1]), 500)
        self.assertEqual(len(test[1]), 1500)
        self.assertFalse(np.array_equal(val[0][:500], test[0][:500]))

    def test_env_with_val_data_reports_test_and_decides_on_validation(self) -> None:
        parts, val, test = make_federated_splits(seed=42)
        clients = default_clients_from_config(partitions=parts)
        env = FederatedRLEnv(clients=clients, test_data=test, val_data=val, max_rounds=3, seed=42)
        env.reset()
        self.assertAlmostEqual(env.current_acc, evaluate_accuracy(env.weights, val))
        self.assertAlmostEqual(env.test_acc, evaluate_accuracy(env.weights, test))

        prev_val = env.current_acc
        _, _, _, info = env.step(0)
        self.assertAlmostEqual(info["accuracy"], evaluate_accuracy(env.weights, test))
        self.assertAlmostEqual(info["val_accuracy"], evaluate_accuracy(env.weights, val))
        self.assertAlmostEqual(info["accuracy_gain"], info["val_accuracy"] - prev_val)

    def test_env_without_val_data_is_legacy_single_split(self) -> None:
        env = self._env()
        self.assertIs(env.val_data, env.test_data)
        env.reset()
        _, _, _, info = env.step(0)
        self.assertEqual(info["val_accuracy"], info["accuracy"])
        self.assertEqual(info["val_loss"], info["loss"])

    def test_q_training_pools_envs_from_different_data_seeds(self) -> None:
        env_a = self._env(data_seed=42)
        env_b = self._env(data_seed=1042)
        q = TabularQLearningScheduler(env_a.actions, seed=1)
        q.train(env_a, episodes=4, envs=[env_a, env_b])
        self.assertGreater(len(q.q_table), 0)

        narrow = FederatedRLEnv(
            clients=env_a.clients, test_data=env_a.test_data,
            allowed_subset_sizes=(2,), max_rounds=3, seed=42,
        )
        with self.assertRaises(ValueError):
            q.train(env_a, episodes=1, envs=[narrow])

    def test_experiment_reports_validation_selection_and_test_reporting(self) -> None:
        out = run_pipeline_experiment(
            rounds=3, q_episodes=3, morl_episodes=1, train_data_seeds=2
        )
        self.assertEqual(out["config"]["data_split"]["rl_selection_metric"], "validation_accuracy")
        self.assertEqual(out["config"]["data_split"]["reported_metric"], "test_accuracy")
        self.assertEqual(out["config"]["train_data_seeds"], 2)


try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestModelBackends(unittest.TestCase):
    """--model numpy (default) vs torch_mlp / torch_cnn (MNIST, or the offline fallback)."""

    def test_invalid_model_and_missing_torch_partitions_raise(self) -> None:
        parts, val, test = make_federated_splits(seed=42)
        clients = default_clients_from_config(partitions=parts)
        with self.assertRaises(ValueError):
            FederatedRLEnv(clients=clients, test_data=test, model="bogus")
        with self.assertRaises(ValueError):
            FederatedRLEnv(clients=clients, test_data=test, model="torch_mlp")

    def test_numpy_env_reports_model_and_numpy_provenance_path(self) -> None:
        parts, val, test = make_federated_splits(seed=42)
        clients = default_clients_from_config(partitions=parts)
        env = FederatedRLEnv(clients=clients, test_data=test, val_data=val, max_rounds=2, seed=42)
        env.reset()
        _, _, _, info = env.step((0, 1))
        self.assertEqual(info["model"], "numpy")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_mlp_env_reset_and_one_step(self) -> None:
        bundle = load_mnist_partitions(
            n_clients=4, mode="iid", max_train_samples=200, max_test_samples=100
        )
        x_all, y_all = bundle.test_data
        val, test = (x_all[:25], y_all[:25]), (x_all[25:], y_all[25:])
        clients = default_clients_from_config(partitions=None)
        env = FederatedRLEnv(
            clients=clients, test_data=test, val_data=val, max_rounds=2, seed=42,
            model="torch_mlp", torch_partitions=bundle.partitions,
        )
        env.reset()
        _, _, _, info = env.step((0, 1, 2, 3))
        self.assertEqual(info["model"], "torch_mlp")
        self.assertGreaterEqual(info["accuracy"], 0.0)
        self.assertLessEqual(info["accuracy"], 1.0)
        self.assertIn("val_accuracy", info)
        self.assertGreater(len(info["trained_ids"]), 0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_experiment_reports_model_and_provenance(self) -> None:
        out = run_pipeline_experiment(
            model="torch_mlp", rounds=2, q_episodes=1, morl_episodes=1, train_data_seeds=1
        )
        self.assertEqual(out["config"]["model"], "torch_mlp")
        self.assertIn(
            out["config"]["data_provenance"], ("TORCHVISION_MNIST", "SYNTHETIC_28x28_FALLBACK")
        )

    def test_numpy_experiment_reports_gaussian_provenance(self) -> None:
        out = run_pipeline_experiment(
            model="numpy", rounds=2, q_episodes=1, morl_episodes=1, train_data_seeds=1
        )
        self.assertEqual(out["config"]["model"], "numpy")
        self.assertEqual(out["config"]["data_provenance"], "SYNTHETIC_GAUSSIAN_CLUSTERS")


if __name__ == "__main__":
    unittest.main()
