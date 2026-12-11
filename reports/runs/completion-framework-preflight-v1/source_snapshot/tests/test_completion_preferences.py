"""Independent preference controls; no outputs in this file are model samples."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_preferences import build_pairs, reward_components, dpo_scalar_loss
from agentposttrain.completion_tasks import generate_tasks
from agentposttrain.dialogue import DialogueSession
from test_completion_dialogue import complete_with_test_policy


class PreferenceTests(unittest.TestCase):
    def setUp(self):
        self.task = generate_tasks(counts={"train": 1, "validation": 1, "test": 1})[0]
        self.good = complete_with_test_policy(self.task).record()
        failure = DialogueSession(self.task)
        failure.advance("not JSON")
        self.bad = failure.record()

    def test_only_real_replay_success_failure_context_produces_pair(self):
        group = [self.good, self.good, self.bad, self.bad]
        before = deepcopy(group)
        result = build_pairs(self.task, group)
        self.assertEqual(group, before)
        self.assertEqual(result["summary"]["successes"], 2)
        self.assertEqual(len(result["pairs"]), 1)
        pair = result["pairs"][0]
        self.assertEqual(pair["messages"], self.good["events"][0]["messages"])
        self.assertEqual(pair["chosen"], self.good["events"][0]["raw_response"])
        self.assertEqual(pair["rejected"], "not JSON")
        self.assertNotIn("tool_response", pair["chosen"])

    def test_all_success_or_all_failure_never_invent_preferences(self):
        for record in (self.good, self.bad):
            result = build_pairs(self.task, [record] * 4)
            self.assertFalse(result["pairs"])
            self.assertTrue(result["summary"]["homogeneous_group"])

    def test_forged_replay_and_wrong_group_are_rejected(self):
        forged = deepcopy(self.good)
        forged["final_state"]["orders"].clear()
        with self.assertRaises(ValueError):
            build_pairs(self.task, [forged, self.good, self.bad, self.bad])
        with self.assertRaises(ValueError):
            build_pairs(self.task, [self.good, self.bad])
        task = deepcopy(self.task)
        task["split"] = "test"
        with self.assertRaises(ValueError):
            build_pairs(task, [self.good] * 4)

    def test_reward_is_hand_computed_and_failure_efficiency_is_zero(self):
        reward = reward_components(self.task, self.good)
        self.assertEqual(reward["actual_tool_calls"], 1)
        self.assertEqual(reward["efficiency"], .5)
        self.assertAlmostEqual(reward["total"], .9)
        failure = reward_components(self.task, self.bad)
        self.assertEqual(failure["total"], 0)
        self.assertEqual(failure["efficiency"], 0)

    def test_dpo_formula_reference_anchor_and_stability(self):
        self.assertAlmostEqual(dpo_scalar_loss(-3,-4,-3,-4,.1), math.log(2))
        self.assertLess(dpo_scalar_loss(-2,-4,-3,-4,.1), math.log(2))
        self.assertAlmostEqual(dpo_scalar_loss(-3,-4,-3,-4,.2), math.log(2))
        self.assertTrue(math.isfinite(dpo_scalar_loss(-1e6,0,0,0,.2)))
        for invalid in (True,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                dpo_scalar_loss(invalid,0,0,0,.1)


if __name__ == "__main__":
    unittest.main()
