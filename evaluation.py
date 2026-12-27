"""Ranking and rollout metrics for the recommendation simulator."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from heapq import nlargest
from math import fsum, log2
from random import Random

from environment import RecommendationEnv, State


TOP_K = 10
SHARED_STATE_STEPS = (0, 5, 10, 15)
ScoreItems = Callable[[RecommendationEnv, State], Mapping[str, float]]


def ndcg_at_k(ranked: Sequence[str], relevance: Mapping[str, float], k: int = TOP_K) -> float:
    """Normalize linear click gains against the best ordering of these candidates."""
    if type(k) is not int or k < 0:
        raise ValueError("The ranking cutoff must be a nonnegative integer")

    def dcg(gains: Sequence[float]) -> float:
        return fsum(gain / log2(position + 2) for position, gain in enumerate(gains))

    ideal = dcg(nlargest(k, relevance.values()))
    if ideal <= 0:
        return 0.0
    return dcg([relevance[item_id] for item_id in ranked[:k]]) / ideal


def category_diversity(categories: Sequence[str]) -> float:
    """Return the fraction of unordered item pairs with different categories."""
    size = len(categories)
    if size < 2:
        return 0.0
    same = sum(count * (count - 1) for count in Counter(categories).values())
    return 1.0 - same / (size * (size - 1))


def _evaluate_ranking(
    env: RecommendationEnv, state: State, score_items: ScoreItems,
) -> tuple[str, float, float, float]:
    ranked = env.rank(score_items(env, state), TOP_K)
    relevance = env.relevance()
    diversity = category_diversity([env.items[item_id].category for item_id in ranked])
    return ranked[0], relevance[ranked[0]], ndcg_at_k(ranked, relevance, TOP_K), diversity


def evaluate_policy(
    env: RecommendationEnv, user_ids: Sequence[str], score_items: ScoreItems, *, feedback_seed: int,
) -> dict[str, int | float]:
    """Evaluate live rankings while executing their first item in each session."""
    if not user_ids:
        raise ValueError("Evaluation requires at least one user")
    feedback_rng = Random(feedback_seed)
    category_indices = {name: index for index, name in enumerate(env.categories)}
    exposed_items: set[str] = set()
    exposed_categories: set[str] = set()
    steps = total_reward = session_category_count = 0
    expected_reward = ranking_quality = diversity = 0.0
    interests = qualities = fatigues = 0.0

    for user_id in user_ids:
        state = env.reset(user_id, seed=feedback_rng.getrandbits(64))
        session_categories: set[str] = set()
        terminated = False
        while not terminated:
            item_id, probability, ndcg, list_diversity = _evaluate_ranking(env, state, score_items)
            item = env.items[item_id]
            category_index = category_indices[item.category]
            interests += state.interests[category_index]
            qualities += item.quality
            fatigues += state.fatigue[category_index]
            expected_reward += probability
            ranking_quality += ndcg
            diversity += list_diversity
            exposed_items.add(item_id)
            session_categories.add(item.category)
            state, reward, terminated = env.step(item_id)
            total_reward += reward
            steps += 1
        exposed_categories.update(session_categories)
        session_category_count += len(session_categories)

    sessions = len(user_ids)
    categories = len(env.categories)
    return {
        "sessions": sessions,
        "environment_steps": steps,
        "mean_episode_return": total_reward / sessions,
        "mean_step_reward": total_reward / steps,
        "mean_expected_step_reward": expected_reward / steps,
        "ndcg_at_10": ranking_quality / steps,
        "category_diversity_at_10": diversity / steps,
        "category_coverage": len(exposed_categories) / categories,
        "mean_session_category_coverage": session_category_count / (sessions * categories),
        "item_coverage": len(exposed_items) / len(env.items),
        "mean_action_interest": interests / steps,
        "mean_action_quality": qualities / steps,
        "mean_action_fatigue": fatigues / steps,
    }


def evaluate_shared_ranking(
    env: RecommendationEnv, user_ids: Sequence[str], score_items: ScoreItems, *, context_seed: int,
) -> dict[str, int | float]:
    """Compare rankings on snapshots reached by a fixed random exposure sequence."""
    if not user_ids:
        raise ValueError("Shared-state evaluation requires at least one user")
    rng = Random(context_seed)
    snapshot_steps = {step for step in SHARED_STATE_STEPS if step < env.horizon}
    last_snapshot = max(snapshot_steps)
    contexts = 0
    ranking_quality = diversity = 0.0

    for user_id in user_ids:
        state = env.reset(user_id, seed=rng.getrandbits(64))
        for step in range(last_snapshot + 1):
            if step in snapshot_steps:
                _, _, ndcg, list_diversity = _evaluate_ranking(env, state, score_items)
                contexts += 1
                ranking_quality += ndcg
                diversity += list_diversity
            if step < last_snapshot:
                random_item = rng.choice(env.available_items())
                state, _, _ = env.step(random_item)

    return {
        "shared_contexts": contexts,
        "shared_state_ndcg_at_10": ranking_quality / contexts,
        "shared_state_category_diversity_at_10": diversity / contexts,
    }
