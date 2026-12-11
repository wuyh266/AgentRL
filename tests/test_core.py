"""框架自测。没有会失败的测试，就不该重构。

     .venv\\Scripts\\python.exe -m unittest discover -s tests -v

只依赖标准库（这台机器上装 pytest 会卡住）。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentrl import generate, oracle, pool  # noqa: E402
from agentrl.driver import CassetteDriver  # noqa: E402
from agentrl.errors import CassetteMiss, SpecError, UnsupportedTransition  # noqa: E402
from agentrl.predicate import evaluate  # noqa: E402
from agentrl.runtime import Env, Runtime  # noqa: E402
from agentrl.spec import EnvSpec  # noqa: E402
from agentrl.state import state_key  # noqa: E402

SPEC_PATH = ROOT / "adapters" / "medusa_order" / "spec.json"
CASSETTE_PATH = ROOT / "adapters" / "medusa_order" / "cassette_observed.jsonl"


def load_spec() -> EnvSpec:
    return EnvSpec.from_path(SPEC_PATH)


class TestPredicate(unittest.TestCase):
    def test_missing_field_is_false_not_true(self):
        self.assertFalse(evaluate({"field": "nope", "op": "eq", "value": 1}, {"a": 1}))

    def test_monotonic_needs_before(self):
        pred = {"monotonic": "refund_count", "direction": "non_decreasing"}
        self.assertTrue(evaluate(pred, {"refund_count": 2}, before={"refund_count": 1}))
        self.assertFalse(evaluate(pred, {"refund_count": 0}, before={"refund_count": 1}))
        with self.assertRaises(SpecError):
            evaluate(pred, {"refund_count": 2})

    def test_implies(self):
        pred = {"implies": [{"field": "a", "op": "eq", "value": 1}, {"field": "b", "op": "eq", "value": 2}]}
        self.assertTrue(evaluate(pred, {"a": 0, "b": 0}))
        self.assertFalse(evaluate(pred, {"a": 1, "b": 0}))


class TestSpec(unittest.TestCase):
    def test_real_spec_loads(self):
        spec = load_spec()
        self.assertEqual(spec.env_id, "medusa-order/cancel-and-refund")
        coverage = spec.coverage()
        self.assertEqual(coverage["states"], 4)
        self.assertEqual(coverage["pairs_modeled"], 12)
        self.assertAlmostEqual(coverage["rate"], 0.75)
        self.assertEqual(spec.evidence_counts()["observed"], 3)

    def test_rejects_unnormalized_state_key(self):
        raw = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        key = next(iter(raw["transitions"]))
        raw["transitions"][json.dumps(json.loads(key), indent=1)] = raw["transitions"].pop(key)
        with self.assertRaises(SpecError) as context:
            EnvSpec.from_dict(raw)
        self.assertIn("未规范化", str(context.exception))

    def test_rejects_unknown_action_in_transition(self):
        raw = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        first = next(iter(raw["transitions"]))
        raw["transitions"][first]["teleport"] = {"accepted": False}
        with self.assertRaises(SpecError):
            EnvSpec.from_dict(raw)

    def test_rejects_accepted_without_state(self):
        raw = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        first = next(iter(raw["transitions"]))
        raw["transitions"][first]["cancel"]["state"] = None
        with self.assertRaises(SpecError):
            EnvSpec.from_dict(raw)


class TestRuntime(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec()
        self.runtime = Runtime(self.spec)

    def test_observed_transition(self):
        start = self.runtime.reset(variant="paid")
        result = self.runtime.step(start, "cancel")
        self.assertTrue(result.accepted)
        self.assertEqual(result.state["payment_status"], "refunded")
        self.assertEqual(result.state["refund_count"], 1)
        self.assertEqual(result.info["evidence"], "observed")

    def test_rejected_transition_keeps_state(self):
        state = {
            "fulfillment_status": "not_fulfilled",
            "payment_status": "canceled",
            "refund_count": 0,
            "status": "canceled",
        }
        result = self.runtime.step(state, "cancel")
        self.assertFalse(result.accepted)
        self.assertEqual(result.state, state)

    def test_unmodeled_raises(self):
        state = self.runtime.reset(variant="unpaid")
        with self.assertRaises(UnsupportedTransition) as context:
            self.runtime.step(state, "fulfill")
        self.assertIn("fulfill", str(context.exception))

    def test_invariant_violation_detected(self):
        # 直接构造"退款变少"的转移，看 invariant 是否抓到
        spec = load_spec()
        before = {
            "fulfillment_status": "not_fulfilled",
            "payment_status": "refunded",
            "refund_count": 1,
            "status": "canceled",
        }
        violations = Runtime(spec).check_invariants(before, dict(before, refund_count=0))
        self.assertTrue(violations)
        self.assertEqual(violations[0]["name"], "refund-count-never-decreases")

    def test_env_reaches_goal(self):
        env = Env(self.spec, task_id="cancel-paid-refund")
        env.step("cancel")
        self.assertTrue(env.success)
        self.assertTrue(env.done)

    def test_env_goal_requires_refund(self):
        env = Env(self.spec, task_id="collect-then-cancel")
        env.step("cancel")
        self.assertFalse(env.success)
        env.step("collect")  # 已被取消，应被拒绝
        self.assertFalse(env.success)


class TestCassette(unittest.TestCase):
    def test_replay_is_clean(self):
        report = oracle.replay_cassette(load_spec(), CASSETTE_PATH)
        self.assertEqual(report["compared_steps"], 3)
        self.assertEqual(report["transition_agreement"], 1.0)

    def test_replay_detects_a_wrong_model(self):
        raw = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        paid = state_key(
            {
                "fulfillment_status": "not_fulfilled",
                "payment_status": "captured",
                "refund_count": 0,
                "status": "pending",
            }
        )
        raw["transitions"][paid]["cancel"]["state"]["refund_count"] = 0  # 模型说没退款
        report = oracle.replay_cassette(EnvSpec.from_dict(raw), CASSETTE_PATH)
        self.assertLess(report["transition_agreement"], 1.0)
        self.assertTrue(any(diff["kind"] == "state_mismatch" for diff in report["differences"]))

    def test_strict_replay_raises_on_wrong_action(self):
        driver = CassetteDriver(CASSETTE_PATH)
        driver.reset(
            {
                "fulfillment_status": "not_fulfilled",
                "payment_status": "not_paid",
                "refund_count": 0,
                "status": "pending",
            }
        )
        with self.assertRaises(CassetteMiss):
            driver.act("collect")

    def test_strict_replay_raises_on_wrong_start(self):
        driver = CassetteDriver(CASSETTE_PATH)
        with self.assertRaises(CassetteMiss):
            driver.reset({"status": "pending"})


class TestGenerate(unittest.TestCase):
    def test_generated_tasks_are_solvable(self):
        spec = load_spec()
        tasks = generate.sample_tasks(spec, 8, seed=5)
        self.assertEqual(len(tasks), 8)
        for task in tasks:
            check = generate.verify_task(spec, task)
            self.assertTrue(check["solvable"], task)
            self.assertLessEqual(check["steps"], task["budget"])

    def test_generator_refuses_budget_below_distance(self):
        spec = load_spec()
        task = {
            "id": "too-tight",
            "initial_state": spec.variants["unpaid"],
            "goal": {"all": [
                {"field": "status", "op": "eq", "value": "canceled"},
                {"field": "refund_count", "op": "gte", "value": 1},
            ]},
            "budget": 1,
        }
        self.assertFalse(generate.verify_task(spec, task)["solvable"])

    def test_unreachable_goal_is_rejected(self):
        spec = load_spec()
        with self.assertRaises(SpecError):
            generate.distances_to_goal(spec, {"field": "status", "op": "eq", "value": "completed"})


class TestPool(unittest.TestCase):
    def test_episode_seed_is_stable(self):
        self.assertEqual(pool.episode_seed(7, 3), pool.episode_seed(7, 3))
        self.assertNotEqual(pool.episode_seed(7, 3), pool.episode_seed(7, 4))

    def test_one_episode_runs_in_subprocess(self):
        from agentrl.cli import run_episode_job

        spec = load_spec()
        task = next(task for task in spec.tasks if task["id"] == "cancel-paid-refund")
        result = pool.isolated_episode(
            {
                "episode_id": "t0",
                "spec": str(SPEC_PATH),
                "task_id": "cancel-paid-refund",
                "variant": task["variant"],
                "initial_state": None,
                "goal": task["goal"],
                "budget": task["budget"],
                "policy": "scripted",
                "actions": "cancel",
                "seed": 1,
            },
            timeout=60,
        )
        self.assertIsNone(result.get("error"), result)
        self.assertTrue(result["success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
