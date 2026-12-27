import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from environment import RecommendationEnv


class RecommendationEnvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.data_path = Path(directory.name) / "fixture.json"
        cls.data_path.write_text(
            json.dumps(
                {
                    "categories": ["A", "B"],
                    "items": [
                        {
                            "item_id": item_id,
                            "category": item_id[0],
                            "quality": 0.8,
                            "title": item_id,
                        }
                        for item_id in ("A1", "A2", "A3", "B1", "B2", "B3")
                    ],
                    "users": [
                        {"user_id": "u1", "interests": [0.9, 0.7]},
                        {"user_id": "u2", "interests": [0.3, 0.8]},
                    ],
                }
            ),
            encoding="utf-8",
        )

    def new_environment(self, seed=8):
        env = RecommendationEnv.from_json(self.data_path, horizon=3)
        env.reset("u1", seed)
        return env

    def test_consecutive_exposures_and_switching_change_future_probability(self):
        repeat = self.new_environment()
        switch = self.new_environment()
        self.assertAlmostEqual(repeat.click_probability("A3"), 0.865)
        self.assertAlmostEqual(repeat.click_probability("B2"), 0.735)

        for env in (repeat, switch):
            state, _, _ = env.step("A1")
            self.assertAlmostEqual(state.fatigue[0], 0.30)
            self.assertAlmostEqual(env.click_probability("A3"), 0.685)

        repeat_state, _, _ = repeat.step("A2")
        switch_state, _, _ = switch.step("B1")

        self.assertAlmostEqual(repeat_state.fatigue[0], 0.54)
        self.assertAlmostEqual(repeat_state.fatigue[1], 0.00)
        self.assertAlmostEqual(switch_state.fatigue[0], 0.24)
        self.assertAlmostEqual(switch_state.fatigue[1], 0.30)
        self.assertAlmostEqual(repeat.click_probability("A3"), 0.541)
        self.assertAlmostEqual(repeat.click_probability("B2"), 0.735)
        self.assertAlmostEqual(switch.click_probability("A3"), 0.721)
        self.assertAlmostEqual(switch.click_probability("B2"), 0.555)

    def test_seed_reproduces_rewards_and_states_across_resets(self):
        env = self.new_environment()
        actions = ("A1", "B1", "A2")
        first = [env.step(item_id) for item_id in actions]

        env.reset("u1", 8)
        replay = [env.step(item_id) for item_id in actions]
        other_env = self.new_environment()
        separate_replay = [other_env.step(item_id) for item_id in actions]

        self.assertEqual(replay, first)
        self.assertEqual(separate_replay, first)
        self.assertTrue(all(reward in (0, 1) for _, reward, _ in first))

    def test_rejected_action_preserves_state_and_random_stream(self):
        for invalid_action in ("missing", "A1"):
            with self.subTest(action=invalid_action):
                trial = self.new_environment()
                baseline = self.new_environment()
                self.assertEqual(trial.step("A1"), baseline.step("A1"))
                state_before = trial.state

                with self.assertRaises(ValueError):
                    trial.step(invalid_action)

                self.assertEqual(trial.state, state_before)
                self.assertEqual(trial.step("A2"), baseline.step("A2"))

    def test_horizon_and_reset_clear_session_history(self):
        env = self.new_environment()
        self.assertFalse(env.step("A1")[2])
        self.assertFalse(env.step("A2")[2])
        terminal_state, _, terminated = env.step("B1")

        self.assertTrue(terminated)
        self.assertEqual(terminal_state.step, 3)
        self.assertEqual(terminal_state.exposed_items, {"A1", "A2", "B1"})
        with self.assertRaises(RuntimeError):
            env.step("B2")
        self.assertEqual(env.state, terminal_state)

        state = env.reset("u2", 8)
        self.assertEqual(state.step, 0)
        self.assertEqual(state.interests, (0.3, 0.8))
        self.assertEqual(state.fatigue, (0.0, 0.0))
        self.assertFalse(state.exposed_items)
        self.assertEqual(env.available_items(), ("A1", "A2", "A3", "B1", "B2", "B3"))

    def test_rank_filters_exposed_items_and_does_not_advance_session(self):
        env = self.new_environment()
        baseline = self.new_environment()
        env.step("A1")
        baseline.step("A1")
        state_before = env.state
        scores = {"B3": 0.1, "B2": 0.9, "B1": 0.7, "A3": 0.2, "A2": 0.9, "A1": 1.0}

        self.assertEqual(env.rank(scores, 3), ("A2", "B2", "B1"))
        self.assertEqual(env.state, state_before)
        self.assertEqual(env.step("A2"), baseline.step("A2"))


if __name__ == "__main__":
    unittest.main()
