"""agent-drift-detector 单元测试。"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from agent_drift_detector import (  # noqa: E402
    BehaviorSample, BehaviorWindow, population_stability_index, z_score,
    DriftSignal, DriftPolicy, DriftDetector, DriftHistory,
    build_demo_windows, main,
)


class TestBehaviorSample(unittest.TestCase):
    def test_to_dict(self):
        s = BehaviorSample("search", 100, 0.9, True)
        self.assertEqual(s.to_dict()["tool"], "search")
        self.assertTrue(s.to_dict()["error"])


class TestBehaviorWindow(unittest.TestCase):
    def test_empty_window(self):
        w = BehaviorWindow("empty")
        self.assertEqual(w.tool_distribution(), {})
        self.assertEqual(w.mean_latency(), 0.0)
        self.assertEqual(w.error_rate(), 0.0)

    def test_tool_distribution(self):
        w = BehaviorWindow("w", [BehaviorSample("a", 1, 1), BehaviorSample("a", 1, 1),
                                 BehaviorSample("b", 1, 1)])
        self.assertAlmostEqual(w.tool_distribution()["a"], round(2 / 3, 6), places=6)
        self.assertAlmostEqual(w.tool_distribution()["b"], 1 / 3, places=6)

    def test_mean_latency(self):
        w = BehaviorWindow("w", [BehaviorSample("a", 100, 1), BehaviorSample("a", 300, 1)])
        self.assertEqual(w.mean_latency(), 200.0)

    def test_std_latency(self):
        w = BehaviorWindow("w", [BehaviorSample("a", 100, 1), BehaviorSample("a", 300, 1)])
        self.assertGreater(w.std_latency(), 0)

    def test_single_sample_std_zero(self):
        w = BehaviorWindow("w", [BehaviorSample("a", 100, 1)])
        self.assertEqual(w.std_latency(), 0.0)

    def test_mean_score_and_error_rate(self):
        w = BehaviorWindow("w", [BehaviorSample("a", 1, 0.8, True),
                                 BehaviorSample("a", 1, 0.6, False)])
        self.assertAlmostEqual(w.mean_score(), 0.7)
        self.assertEqual(w.error_rate(), 0.5)

    def test_to_dict(self):
        self.assertEqual(build_demo_windows()[0].to_dict()["name"], "baseline-week")


class TestPSI(unittest.TestCase):
    def test_identical_distributions(self):
        d = {"a": 0.5, "b": 0.5}
        self.assertAlmostEqual(population_stability_index(d, d), 0.0, places=4)

    def test_different_distributions(self):
        a = {"a": 0.9, "b": 0.1}
        b = {"a": 0.1, "b": 0.9}
        self.assertGreater(population_stability_index(a, b), 0.5)

    def test_epsilon_handles_missing_key(self):
        a = {"a": 1.0}
        b = {"b": 1.0}
        self.assertGreater(population_stability_index(a, b), 0)

    def test_symmetric(self):
        a = {"a": 0.7, "b": 0.3}
        b = {"a": 0.2, "b": 0.8}
        self.assertAlmostEqual(population_stability_index(a, b),
                               population_stability_index(b, a), places=3)


class TestZScore(unittest.TestCase):
    def test_zero_std(self):
        self.assertEqual(z_score(100, 100, 0), 0.0)

    def test_positive(self):
        self.assertEqual(z_score(120, 100, 10), 2.0)

    def test_negative(self):
        self.assertEqual(z_score(80, 100, 10), -2.0)


class TestDetector(unittest.TestCase):
    def test_demo_detects_alert(self):
        base, obs = build_demo_windows()
        report = DriftDetector(base, obs).detect()
        self.assertEqual(report.level, "ALERT")

    def test_identical_is_stable(self):
        base, _ = build_demo_windows()
        report = DriftDetector(base, base).detect()
        self.assertEqual(report.level, "STABLE")

    def test_four_signals(self):
        base, obs = build_demo_windows()
        report = DriftDetector(base, obs).detect()
        self.assertEqual(len(report.signals), 4)

    def test_advice_nonempty_on_alert(self):
        base, obs = build_demo_windows()
        report = DriftDetector(base, obs).detect()
        self.assertTrue(report.advice)

    def test_render_text(self):
        base, obs = build_demo_windows()
        report = DriftDetector(base, obs).detect()
        self.assertIn("漂移等级", report.render_text())

    def test_to_dict(self):
        base, obs = build_demo_windows()
        d = DriftDetector(base, obs).detect().to_dict()
        self.assertIn("signals", d)
        self.assertEqual(len(d["signals"]), 4)

    def test_custom_strict_policy(self):
        base, obs = build_demo_windows()
        policy = DriftPolicy(psi_warn=10.0, psi_alert=20.0,
                             latency_z_threshold=100, score_drop_threshold=1,
                             error_rate_jump=1)
        report = DriftDetector(base, obs).detect(policy)
        self.assertEqual(report.level, "STABLE")

    def test_top_changed_tool(self):
        self.assertEqual(DriftDetector._top_changed_tool({"a": 1}, {"b": 1}), "a")


class TestSignal(unittest.TestCase):
    def test_to_dict(self):
        s = DriftSignal("x", 1.0, 0.5, True, "detail")
        self.assertTrue(s.to_dict()["triggered"])


class TestDriftHistory(unittest.TestCase):
    def setUp(self):
        base, obs = build_demo_windows()
        self.report = DriftDetector(base, obs).detect()
        stable_base, _ = build_demo_windows()
        self.stable = DriftDetector(stable_base, stable_base).detect()

    def test_append_and_reports(self):
        h = DriftHistory()
        h.append(self.report)
        self.assertEqual(len(h.reports), 1)

    def test_level_counts(self):
        h = DriftHistory()
        h.append(self.report)
        h.append(self.stable)
        counts = h.level_counts()
        self.assertIn("ALERT", counts)
        self.assertIn("STABLE", counts)

    def test_consecutive_drift(self):
        h = DriftHistory()
        h.append(self.stable)
        h.append(self.report)
        h.append(self.report)
        self.assertEqual(h.consecutive_drift(), 2)

    def test_should_escalate(self):
        h = DriftHistory()
        for _ in range(3):
            h.append(self.report)
        self.assertTrue(h.should_escalate(3))

    def test_to_dict(self):
        h = DriftHistory()
        h.append(self.report)
        d = h.to_dict()
        self.assertEqual(d["total"], 1)
        self.assertIn("reports", d)


class TestCLI(unittest.TestCase):
    def test_main(self):
        self.assertEqual(main([]), 0)


if __name__ == "__main__":
    unittest.main()
