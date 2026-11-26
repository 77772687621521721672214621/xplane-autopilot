"""Тесты физики и целевой среды полёта (выполняются при наличии PyTorch)."""
import unittest

from tests._torch import HAVE_ARRAY, torch

if HAVE_ARRAY:
    from autopilot.sim.dynamics import A_THR, DEG, BatchedFlightDynamics, DynamicsConfig
    from autopilot.sim.goal_env import (GOAL_OBS_DIM, GoalEnvConfig, GoalFlightEnv, wrap_pi)
    from autopilot.sim.physics_report import REF, analyse

NOJITTER = dict(init_alt_jitter_m=0.0, init_ias_jitter_ms=0.0)


def _np(t):
    return t.numpy() if hasattr(t, "numpy") else t.cpu().numpy()


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rep = analyse(verbose=False)

    def test_trim_is_exact(self):
        r = self.rep
        self.assertLess(r["trim_resid_lin"], 1e-3); self.assertLess(r["trim_resid_ang"], 1e-3)
        self.assertLess(r["trim_resid_vz"], 1e-3)

    def test_flight_modes_in_typical_ranges(self):
        for k, (lo, hi) in REF.items():
            self.assertTrue(lo <= self.rep[k] <= hi, f"{k}={self.rep[k]} outside {lo}-{hi}")
        self.assertLess(self.rep["max_real_part_all"], 0.0)

    def test_control_polarity_and_adverse_yaw(self):
        for k in ("elevator_up_gives_q_pos", "aileron_right_gives_p_pos", "rudder_right_gives_r_pos",
                  "adverse_yaw_initial_r_neg", "throttle_raises_speed"):
            self.assertEqual(self.rep[k], 1.0, k)

    def test_trimmed_vs_perturbed_reset(self):
        from unittest.mock import patch
        # Проверяем, что tau для дросселя выставляется верно сразу при инициализации (до вызова reset)
        with patch.object(BatchedFlightDynamics, "reset", lambda self, *a, **kw: None):
            d_raw = BatchedFlightDynamics(8, torch.device("cpu"), cfg=DynamicsConfig(**NOJITTER), seed=5)
            self.assertTrue(torch.allclose(d_raw.tau[:, :3], torch.full((8, 3), d_raw.cfg.tau_surfaces)))
            self.assertTrue(torch.allclose(d_raw.tau[:, A_THR], torch.full((8,), d_raw.cfg.tau_throttle)))

        d = BatchedFlightDynamics(128, torch.device("cpu"), cfg=DynamicsConfig(**NOJITTER), seed=5)
        d.dr_scale = 1.0
        d.reset(h_center=1000.0, ias_center=55.0, perturbed=False)
        t = d.telemetry()
        self.assertLess(abs(_np(t["phi"])).max(), 1e-6)
        self.assertLess(abs(_np(t["p"])).max() + abs(_np(t["q"])).max() + abs(_np(t["r"])).max(), 1e-6)
        self.assertLess(abs(_np(t["theta"]) - _np(t["alpha"])).max(), 1e-4)
        self.assertLess(abs(_np(t["vz"])).max(), 1e-3)
        d.reset(h_center=1000.0, ias_center=55.0, perturbed=True)
        t = d.telemetry()
        self.assertGreater(abs(_np(t["phi"])).max(), 2 * DEG)
        self.assertGreater(abs(_np(t["theta"]) - _np(t["alpha"])).max(), 2 * DEG)

    def test_trimmed_reset_settles_under_domain_randomization(self):
        d = BatchedFlightDynamics(256, torch.device("cpu"), cfg=DynamicsConfig(**NOJITTER), seed=3)
        d.dr_scale = 1.0
        d.reset(h_center=1000.0, ias_center=55.0, perturbed=False)
        t0, a = d.telemetry(), d.current_action().clone()
        for _ in range(250):
            d.step(a)
        t1 = d.telemetry()
        self.assertLess(abs(_np(t1["h"]) - _np(t0["h"])).max(), 15.0)
        self.assertLess(abs(_np(t1["ias"]) - _np(t0["ias"])).max(), 6.0)
        self.assertLess(abs(_np(t1["phi"])).max(), 8 * DEG)
        self.assertEqual(int(_np(t1["diverged"]).sum()), 0)


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class EnvTests(unittest.TestCase):
    def make(self, **kw):
        cfg = GoalEnvConfig(num_envs=8, device="cpu", stage=5, **kw)
        return GoalFlightEnv(cfg, seed=0)

    def test_goal_env_defaults(self):
        c = GoalEnvConfig()
        self.assertEqual((c.max_episode_steps, c.tol_alt, c.tol_spd, c.tol_hdg_deg), (960, 20.0, 3.0, 8.0))
        self.assertAlmostEqual(c.w_vz, 1.2)
        self.assertAlmostEqual(c.stage1_trim_prob, 0.5)
        self.assertAlmostEqual(c.w_smooth, 0.15)
        self.assertAlmostEqual(c.w_rates, 0.25)
        self.assertAlmostEqual(c.survival_bonus, 0.5)
        self.assertAlmostEqual(c.terminal_penalty, 20.0)

    def test_reset_step_and_observation(self):
        env = self.make()
        obs, _ = env.reset(seed=0)
        self.assertEqual(tuple(obs.shape), (8, GOAL_OBS_DIM))
        for _ in range(10):
            obs, rew, term, trunc, info = env.step(torch.zeros(8, 4))
        self.assertTrue(_np(obs).__abs__().max() < 1e3 and bool(torch.isfinite(obs).all()))
        self.assertLess(abs(_np(obs)[:, 20:24] - _np(env.dyn.current_action())).max(), 1e-6)

    def test_reset_modes_and_stage1_soft_mixed_reset(self):
        tr = self.make(reset_mode="trimmed"); tr.reset(seed=1)
        pe = self.make(reset_mode="perturbed"); pe.reset(seed=1)
        self.assertLess(abs(_np(tr.dyn.telemetry()["phi"])).max(), 1e-6)
        self.assertGreater(abs(_np(pe.dyn.telemetry()["phi"])).max(), 1 * DEG)
        env = self.make(); env.reset_with_deltas(10, 0, 0, seed=2)
        self.assertLess(abs(_np(env.dyn.telemetry()["phi"])).max(), 1e-6)

        # Stage 1 в mixed: ровно ~50% трима (phi == 0), остальные с мягким возмущением <= 0.35 * 10 deg = 3.5 deg
        s1 = GoalFlightEnv(GoalEnvConfig(num_envs=512, device="cpu", stage=1, reset_mode="mixed"), seed=7)
        s1.reset(seed=7)
        phi_deg = s1.dyn.telemetry()["phi"].abs() / DEG
        trimmed_frac = float((phi_deg < 1e-5).float().mean().item())
        self.assertTrue(0.40 <= trimmed_frac <= 0.60, trimmed_frac)
        self.assertLessEqual(float(phi_deg.max().item()), 3.5 + 1e-4)

    def _terms(self, env, **over):
        """Считает компоненты награды при заданных переопределениях телеметрии."""
        tel = {k: v.clone() if hasattr(v, "clone") else v for k, v in env.dyn.telemetry().items()}
        for k, v in over.items():
            value = torch.as_tensor(v, dtype=tel[k].dtype, device=tel[k].device)
            if value.ndim == 0:
                value = value.expand_as(tel[k])
            else:
                value = torch.broadcast_to(value, tel[k].shape)
            tel[k] = value
        env._compute_reward(tel, env.prev_action)
        return {k: _np(v).mean() for k, v in env.reward_terms.items()}

    def _goals(self, env, dalt=0.0, dhdg_deg=0.0):
        tel = env.dyn.telemetry()
        env.m_alt[...] = 1; env.m_spd[...] = 1; env.m_hdg[...] = 1
        env.h_t[...] = tel["h"] + dalt
        env.v_t[...] = tel["ias"]
        env.psi_t[...] = wrap_pi(tel["psi"] + dhdg_deg * DEG)
        env.prev_err[...] = env._bounded_errors(tel["h"], tel["ias"], tel["psi"])

    def test_vz_pen_target_and_track_w_cache(self):
        env = self.make(reset_mode="trimmed"); env.reset(seed=0)
        self._goals(env, dalt=0.0)
        zero_pen = self._terms(env, vz=0.0)["vz_pen"]
        climb_on_hold = self._terms(env, vz=3.0)["vz_pen"]
        self.assertAlmostEqual(float(zero_pen), 0.0, places=5)
        self.assertLess(float(climb_on_hold), -0.3)

        self._goals(env, dalt=100.0)  # нужно набирать высоту (+3 м/с)
        climbing = self._terms(env, vz=3.0)["vz_pen"]
        sinking = self._terms(env, vz=-3.0)["vz_pen"]
        self.assertAlmostEqual(float(climbing), 0.0, places=5)
        self.assertLess(float(sinking), -1.0)

        # При выключенной оси высоты (m_alt=0) вертикальная скорость не штрафуется
        env.m_alt[...] = 0.0
        self.assertAlmostEqual(float(self._terms(env, vz=4.0)["vz_pen"]), 0.0, places=5)
        env.m_alt[...] = 1.0

        # Обновление веса w_alt на лету должно пересчитывать кэшированный _track_w
        t_before = self._terms(env)["track"]
        env.cfg.w_alt = 3.0
        t_after = self._terms(env)["track"]
        self.assertLess(float(t_after), float(t_before) * 1.5)

    def test_terminal_penalty_logged_and_no_buffer_leak_on_reset(self):
        env = GoalFlightEnv(GoalEnvConfig(num_envs=4, device="cpu", stage=1, reset_mode="trimmed"), seed=1)
        env.reset(seed=1)
        # Имитируем крен > 65 deg на одной среде, чтобы сработало терминальное завершение
        env.dyn.state[0, 6] = 75.0 * DEG
        obs, rew, term, trunc, info = env.step(torch.ones(4, 4))
        self.assertTrue(bool(term[0].item()))
        self.assertIn("terminal_penalty", info["reward_terms"])
        self.assertLess(float(info["reward_terms"]["terminal_penalty"]), 0.0)
        self.assertEqual(int(env.step_count[0].item()), 0)
        self.assertEqual(float(env.ep_return[0].item()), 0.0)
        # Живые среды сохраняют исходное наблюдение без повторного пересчёта шума датчиков
        self.assertTrue(torch.equal(obs[1:], info["final_observation"][1:]))
        self.assertFalse(torch.equal(obs[0], info["final_observation"][0]))

        # Отключение log_reward_terms очищает reward_terms и не оставляет устаревших значений
        env.cfg.log_reward_terms = False
        _, _, _, _, info_off = env.step(torch.zeros(4, 4))
        self.assertEqual(info_off["reward_terms"], {})
        env.cfg.log_reward_terms = True
        _, _, _, _, info_on = env.step(torch.zeros(4, 4))
        self.assertIn("survive", info_on["reward_terms"])

    def test_stage1_sample_stages_skips_redundant_mix(self):
        from unittest.mock import patch
        env = GoalFlightEnv(GoalEnvConfig(num_envs=8, device="cpu", stage=1, mix_current=0.5), seed=0)
        with patch.object(env.dyn, "uniform", side_effect=AssertionError("uniform must not be called on stage 1")):
            stages = env._sample_stages(16)
        self.assertTrue(bool((stages == 1).all()))

    def test_bank_is_penalized_only_when_no_turn_is_commanded(self):
        env = self.make(reset_mode="trimmed"); env.reset(seed=0)
        self._goals(env, dhdg_deg=0.0)
        hold = self._terms(env, phi=25 * DEG)["bank"]
        self._goals(env, dhdg_deg=90.0)
        turn = self._terms(env, phi=25 * DEG)["bank"]
        self.assertLess(hold, -0.5)
        self.assertGreater(turn, -1e-6)
        self._goals(env, dhdg_deg=90.0)
        self.assertLess(self._terms(env, phi=55 * DEG)["bank"], -1.0)

    def test_pitch_is_penalized_only_when_no_climb_is_commanded(self):
        env = self.make(reset_mode="trimmed"); env.reset(seed=0)
        self._goals(env, dalt=0.0)
        hold = self._terms(env, theta=10 * DEG)["pitch"]
        self._goals(env, dalt=100.0)
        climb = self._terms(env, theta=8 * DEG)["pitch"]
        self.assertLess(hold, -0.05)
        self.assertGreater(climb, -1e-6)

    def test_progress_and_goal_bonus(self):
        env = self.make(reset_mode="trimmed"); env.reset(seed=0)
        self._goals(env, dalt=100.0)
        closer = self._terms(env, h=_np(env.h_t) - 90.0)
        self.assertGreater(closer["progress"], 0.0)
        self._goals(env)
        self.assertGreater(self._terms(env)["goal_bonus"], 0.0)

    def test_no_single_term_dominates_in_trimmed_hold(self):
        env = self.make(reset_mode="trimmed"); env.reset_with_deltas(0, 0, 0, seed=1)
        a = env.dyn.current_action().clone()
        sums = {}
        for _ in range(50):
            _, _, _, _, info = env.step(a)
            for k, v in info["reward_terms"].items():
                sums[k] = sums.get(k, 0.0) + float(v) / 50
        penalties = {k: v for k, v in sums.items() if v < 0}
        self.assertTrue(all(abs(v) < 0.25 * sums["survive"] for v in penalties.values()), penalties)

    def test_action_delay_ring_buffer_and_reset_isolation(self):
        env = GoalFlightEnv(GoalEnvConfig(num_envs=4, device="cpu", stage=1, reset_mode="trimmed", action_delay_steps=2), seed=3)
        env.reset(seed=3)
        env._act_delay[:] = 2
        trim0 = env.dyn.current_action().clone()
        # На первом шаге с задержкой 2 физика ещё получает трим, а не единичный скачок
        env.step(torch.ones(4, 4))
        self.assertLess(float((env.dyn.current_action() - trim0).abs().max().item()), 0.15)
        env._reset_idx(torch.tensor([0]))
        self.assertEqual(int(env.step_count[0].item()), 0)

    def test_cuda_graph_step_reset_and_live_weight_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA недоступна")
        # Фиксируем порывы в 0 для побитового сравнения CUDAGraph vs eager (порядок вызовов RNG в графе батчевый)
        dc = DynamicsConfig(init_alt_jitter_m=0.0, init_ias_jitter_ms=0.0, gust_sigma_max_ms=0.0)
        e_eager = GoalFlightEnv(GoalEnvConfig(num_envs=32, device="cuda:0", stage=5, noise_scale=0.0, use_cuda_graph=False), dyn_cfg=dc, seed=11)
        e_graph = GoalFlightEnv(GoalEnvConfig(num_envs=32, device="cuda:0", stage=5, noise_scale=0.0, use_cuda_graph=True), dyn_cfg=dc, seed=11)
        e_eager.reset(seed=11)
        e_graph.reset(seed=11)
        act = e_eager.dyn.current_action().clone()
        e_eager.dyn.state[0, 6] = 75.0 * DEG
        e_graph.dyn.state[0, 6] = 75.0 * DEG
        o1, r1, tm1, tr1, i1 = e_eager.step(act)
        o2, r2, tm2, tr2, i2 = e_graph.step(act)
        self.assertTrue(torch.equal(tm1, tm2))
        self.assertTrue(torch.equal(tr1, tr2))
        self.assertTrue(torch.equal(i1["episode_ids"], i2["episode_ids"]))
        self.assertTrue(torch.allclose(r1[1:], r2[1:], atol=1e-5))
        self.assertTrue(torch.allclose(o1[1:], o2[1:], atol=1e-5))
        self.assertEqual(int(e_graph.step_count[0].item()), 0)
        self.assertEqual(float(e_graph.ep_return[0].item()), 0.0)
        # Живое обновление веса награды и curriculum должны корректно перезахватываться/обновляться
        e_graph.set_curriculum(2, 0.7)
        e_graph.cfg.w_alt = 2.5
        _, r3, _, _, i3 = e_graph.step(act)
        self.assertTrue(bool(torch.isfinite(r3).all()))
        self.assertIn("terminal_penalty", i3["reward_terms"])


if __name__ == "__main__":
    unittest.main()
