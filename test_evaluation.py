import math
import unittest

from environment import Item, RecommendationEnv, User
from evaluation import category_diversity, evaluate_policy, evaluate_shared_ranking, ndcg_at_k


class EvaluationMetricsTest(unittest.TestCase):
    def test_ndcg_uses_linear_gain_and_all_candidates_for_the_ideal_ranking(self):
        relevance = {"a": 0.9, "b": 0.5, "c": 0.1}
        discount = math.log2(3)
        # The best item is absent from the predicted top 2, but still belongs in the ideal top 2.
        expected = (0.5 + 0.1 / discount) / (0.9 + 0.5 / discount)
        self.assertAlmostEqual(ndcg_at_k(("b", "c", "a"), relevance, k=2), expected)
        self.assertAlmostEqual(ndcg_at_k(("a", "b"), relevance, k=2), 1.0)
        self.assertEqual(ndcg_at_k(("x",), {"x": 0.0}), 0.0)

    def test_category_diversity_counts_different_category_pairs(self):
        self.assertAlmostEqual(category_diversity(("a", "a", "b", "b")), 4 / 6)
        self.assertEqual(category_diversity(("a", "a")), 0.0)
        self.assertEqual(category_diversity(("a",)), 0.0)
        self.assertEqual(category_diversity(()), 0.0)

    def test_rollout_coverage_uses_exposures_and_expectation_uses_pre_exposure_state(self):
        env = RecommendationEnv(
            ("a", "b", "c"),
            (
                Item("a1", "a", 0.8, "A1"), Item("a2", "a", 0.6, "A2"),
                Item("b1", "b", 0.7, "B1"), Item("c1", "c", 0.7, "C1"),
            ),
            (User("u1", (0.9, 0.2, 0.3)), User("u2", (0.7, 0.3, 0.1))),
            horizon=2,
        )

        def fixed_order(current_env, _state):
            return {item_id: -index for index, item_id in enumerate(current_env.item_ids)}

        metrics = evaluate_policy(env, ("u1", "u2"), fixed_order, feedback_seed=10)
        self.assertEqual(metrics["sessions"], 2)
        self.assertEqual(metrics["environment_steps"], 4)
        self.assertAlmostEqual(metrics["mean_episode_return"], 2 * metrics["mean_step_reward"])
        self.assertAlmostEqual(metrics["mean_expected_step_reward"], (0.80 + 0.55) / 2)
        self.assertAlmostEqual(metrics["mean_action_interest"], 0.8)
        self.assertAlmostEqual(metrics["mean_action_quality"], 0.7)
        self.assertAlmostEqual(metrics["mean_action_fatigue"], 0.15)
        # The ranked lists include all three categories. Only the two A items are exposed.
        self.assertAlmostEqual(metrics["category_diversity_at_10"], (5 / 6 + 1) / 2)
        self.assertAlmostEqual(metrics["category_coverage"], 1 / 3)
        self.assertAlmostEqual(metrics["mean_session_category_coverage"], 1 / 3)
        self.assertAlmostEqual(metrics["item_coverage"], 0.5)
        self.assertEqual(metrics, evaluate_policy(env, ("u1", "u2"), fixed_order, feedback_seed=10))

    def test_shared_ranking_scores_the_same_random_prefixes_for_different_policies(self):
        env = RecommendationEnv(
            ("a", "b"),
            tuple(Item(str(i), ("a", "b")[i % 2], 0.1 * (i + 1), str(i)) for i in range(8)),
            (User("u1", (0.8, 0.2)), User("u2", (0.3, 0.7))),
            horizon=6,
        )
        observed = {"ascending": [], "descending": []}

        def scorer(name, direction):
            def score(current_env, state):
                observed[name].append(state)
                return {item_id: direction * int(item_id) for item_id in current_env.available_items()}

            return score

        users = ("u1", "u2")
        low_first = evaluate_shared_ranking(env, users, scorer("ascending", -1), context_seed=20)
        high_first = evaluate_shared_ranking(env, users, scorer("descending", 1), context_seed=20)
        self.assertEqual(low_first["shared_contexts"], 4)
        self.assertEqual(high_first["shared_contexts"], 4)
        self.assertEqual(observed["ascending"], observed["descending"])
        self.assertEqual([state.step for state in observed["ascending"]], [0, 5, 0, 5])
        self.assertNotAlmostEqual(low_first["shared_state_ndcg_at_10"], high_first["shared_state_ndcg_at_10"])


if __name__ == "__main__":
    unittest.main()
