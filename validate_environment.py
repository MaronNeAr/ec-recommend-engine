"""Check the bundled dataset and run reproducible simulator scenarios."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from environment import RecommendationEnv


DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "simulation_data.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Validation failed: {message}")


def validate(env: RecommendationEnv, seed: int) -> dict:
    require(len(env.items) >= 200 and len(env.users) >= 500, "need at least 200 items and 500 users")
    item_counts = Counter(item.category for item in env.items.values())
    favorite_counts = Counter(
        env.categories[max(range(len(env.categories)), key=user.interests.__getitem__)]
        for user in env.users.values()
    )
    distinct_profiles = len({user.interests for user in env.users.values()})
    require(set(item_counts) == set(env.categories), "catalog does not cover every category")
    require(set(favorite_counts) == set(env.categories), "user profiles omit a favorite category")
    require(distinct_profiles == len(env.users), "some users have identical preference vectors")

    user = next(iter(env.users.values()))
    primary = env.categories[max(range(len(env.categories)), key=user.interests.__getitem__)]
    same_category = [item for item in env.items.values() if item.category == primary]
    require(len(same_category) >= 3 and len(env.categories) > 1, "counterfactual needs two populated categories")
    first, repeat, probe = same_category[:3]
    alternative = next(item for item in env.items.values() if item.category != primary)

    env.reset(user.user_id, seed)
    env.step(first.item_id)
    env.step(repeat.item_id)
    repeated_probability = env.click_probability(probe.item_id)

    env.reset(user.user_id, seed)
    env.step(first.item_id)
    env.step(alternative.item_id)
    switched_probability = env.click_probability(probe.item_id)
    require(repeated_probability < switched_probability, "repeated exposure should increase fatigue for the probe")

    actions = env.item_ids[:env.horizon]

    def replay():
        env.reset(user.user_id, seed)
        return [env.step(item_id) for item_id in actions]

    trace = replay()
    require(trace == replay(), "equal seeds and actions produced different sessions")
    require(all(not done for _, _, done in trace[:-1]), "session terminated early")
    require(trace[-1][2] and not env.available_items(), "session did not terminate at its horizon")

    return {
        "items": len(env.items),
        "users": len(env.users),
        "distinct_interest_profiles": distinct_profiles,
        "items_by_category": dict(item_counts),
        "favorite_users_by_category": dict(favorite_counts),
        "fatigue_check": {
            "user_id": user.user_id,
            "category": primary,
            "alternate_category": alternative.category,
            "probe_item": probe.item_id,
            "probability_after_repeat": round(repeated_probability, 4),
            "probability_after_switch": round(switched_probability, 4),
        },
        "seeded_replay": {"seed": seed, "steps": len(trace), "clicks": sum(reward for _, reward, _ in trace)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    env = RecommendationEnv.from_json(args.data)
    print(json.dumps(validate(env, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
