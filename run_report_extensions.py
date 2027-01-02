"""Rescore the archived policies on fixed holdout trajectories for the report."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import fsum, isclose
from pathlib import Path
from random import Random

import torch

from environment import RecommendationEnv
from rl_core import load_checkpoint
from run_evaluation import ALGORITHMS, ROOT, TRAINING_SEEDS, model_scorer, write_csv
from train import split_users


FATIGUE_PENALTIES = (0.0, 0.3, 0.6, 0.9)
FEEDBACK_SEEDS = tuple(range(2027, 2037))
PHASE_LENGTH = 5


@dataclass(frozen=True)
class Exposure:
    base_probability: float
    fatigue: float

    def probability(self, penalty: float) -> float:
        return min(0.98, max(0.02, self.base_probability - penalty * self.fatigue))


def collect_exposures(env: RecommendationEnv, users: list[str], checkpoint: Path) -> list[Exposure]:
    score = model_scorer(load_checkpoint(checkpoint, env))
    category_indices = {category: i for i, category in enumerate(env.categories)}
    exposures = []
    for user in users:
        state = env.reset(user, seed=0)
        for _ in range(env.horizon):
            item_id, = env.rank(score(env, state), 1)
            item = env.items[item_id]
            index = category_indices[item.category]
            base = 0.65 * state.interests[index] + 0.35 * item.quality
            exposure = Exposure(base, state.fatigue[index])
            assert isclose(exposure.probability(0.6), env.click_probability(item_id), abs_tol=1e-12)
            exposures.append(exposure)
            state, _, _ = env.step(item_id)
    return exposures


def feedback_draws(seed: int, sessions: int, horizon: int) -> list[float]:
    session_seeds = Random(seed)
    draws = []
    for _ in range(sessions):
        stream = Random(session_seeds.getrandbits(64))
        draws.extend(stream.random() for _ in range(horizon))
    return draws


def clicks_for(probabilities: list[float], draws: list[float], sessions: int) -> float:
    return sum(draw < probability for draw, probability in zip(draws, probabilities, strict=True)) / sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "report_extensions")
    args = parser.parse_args()

    torch.set_num_threads(1)
    env = RecommendationEnv.from_json(ROOT / "data" / "simulation_data.json")
    _, users = split_users(env, 2026)
    sessions = len(users)
    cohorts = defaultdict(list)
    for position, user_id in enumerate(users):
        interests = env.users[user_id].interests
        category = env.categories[max(range(len(interests)), key=interests.__getitem__)]
        start = position * env.horizon
        cohorts[category].extend(range(start, start + env.horizon))
    phases = {
        start: [
            session * env.horizon + step
            for session in range(sessions)
            for step in range(start, min(start + PHASE_LENGTH, env.horizon))
        ]
        for start in range(0, env.horizon, PHASE_LENGTH)
    }
    feedback = {seed: feedback_draws(seed, sessions, env.horizon) for seed in FEEDBACK_SEEDS}
    with (ROOT / "artifacts" / "part5" / "per_seed_metrics.csv").open(newline="", encoding="utf-8") as stream:
        archived = {(row["policy"], row["training_seed"]): row for row in csv.DictReader(stream)}

    sensitivity = []
    replay = []
    cohorts_report = []
    phase_report = []
    pairing_report = []
    for seed in TRAINING_SEEDS:
        path = ROOT / "artifacts" / ("part3" if seed == 42 else f"part5/seeds/{seed}")
        default_probabilities = {}
        for algorithm in ALGORITHMS:
            exposures = collect_exposures(env, users, path / algorithm / "checkpoint.pt")
            original = archived[(algorithm, str(seed))]
            mean_fatigue = fsum(exposure.fatigue for exposure in exposures) / len(exposures)
            for penalty in FATIGUE_PENALTIES:
                probabilities = [exposure.probability(penalty) for exposure in exposures]
                expected = fsum(probabilities) / sessions
                default_draws = clicks_for(probabilities, feedback[2027], sessions)
                sensitivity.append({
                    "policy": algorithm, "training_seed": seed, "fatigue_penalty": penalty,
                    "expected_clicks_per_session": expected, "sampled_clicks_per_session": default_draws,
                    "mean_exposure_fatigue": mean_fatigue,
                    "floor_share": probabilities.count(0.02) / len(probabilities),
                })
                if penalty == 0.6:
                    default_probabilities[algorithm] = probabilities
                    if default_draws != float(original["mean_episode_return"]) or not isclose(
                        expected / env.horizon, float(original["mean_expected_step_reward"]), abs_tol=1e-12,
                    ):
                        raise ValueError(f"Default reward does not reproduce the archive for {algorithm}/{seed}")
                    for feedback_seed, draws in feedback.items():
                        replay.append({
                            "policy": algorithm, "training_seed": seed, "feedback_seed": feedback_seed,
                            "sampled_clicks_per_session": clicks_for(probabilities, draws, sessions),
                            "expected_clicks_per_session": expected,
                        })
                    for category, indices in cohorts.items():
                        count = len(indices) // env.horizon
                        cohorts_report.append({
                            "policy": algorithm, "training_seed": seed, "favorite_category": category,
                            "sessions": count,
                            "expected_clicks_per_session": fsum(probabilities[i] for i in indices) / count,
                            "sampled_clicks_per_session": sum(
                                feedback[2027][i] < probabilities[i] for i in indices
                            ) / count,
                            "mean_exposure_fatigue": fsum(exposures[i].fatigue for i in indices) / len(indices),
                        })
                    for start, indices in phases.items():
                        phase_report.append({
                            "policy": algorithm, "training_seed": seed, "first_step": start + 1,
                            "last_step": min(start + PHASE_LENGTH, env.horizon), "sessions": sessions,
                            "expected_clicks_per_session": fsum(probabilities[i] for i in indices) / sessions,
                            "sampled_clicks_per_session": sum(
                                feedback[2027][i] < probabilities[i] for i in indices
                            ) / sessions,
                            "mean_exposure_fatigue": fsum(exposures[i].fatigue for i in indices) / len(indices),
                            "mean_base_probability": fsum(exposures[i].base_probability for i in indices) / len(indices),
                        })
        for left, right in combinations(ALGORITHMS, 2):
            left_probabilities = default_probabilities[left]
            right_probabilities = default_probabilities[right]
            differences = [
                second - first
                for first, second in zip(left_probabilities, right_probabilities, strict=True)
            ]
            pairing_report.append({
                "left_policy": left, "right_policy": right, "training_seed": seed,
                "sessions": sessions, "exposures": len(differences),
                "expected_difference": fsum(differences) / sessions,
                "sampled_difference": clicks_for(right_probabilities, feedback[2027], sessions)
                - clicks_for(left_probabilities, feedback[2027], sessions),
                "expected_discordant_steps": fsum(abs(delta) for delta in differences),
                "variance_shared_feedback": fsum(abs(delta) - delta ** 2 for delta in differences) / sessions ** 2,
                "variance_independent_feedback": fsum(
                    probability * (1 - probability)
                    for probability in (*left_probabilities, *right_probabilities)
                ) / sessions ** 2,
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "fixed_policy_sensitivity.csv", sensitivity)
    write_csv(args.output_dir / "feedback_seed_replay.csv", replay)
    write_csv(args.output_dir / "preference_cohorts.csv", cohorts_report)
    write_csv(args.output_dir / "session_phase_metrics.csv", phase_report)
    write_csv(args.output_dir / "paired_feedback_variance.csv", pairing_report)
    print(
        f"Verified the 15 archived defaults; wrote {len(sensitivity)} sensitivity, "
        f"{len(replay)} replay, {len(cohorts_report)} cohort, {len(phase_report)} phase, "
        f"and {len(pairing_report)} paired-feedback rows."
    )


if __name__ == "__main__":
    main()
