"""Evaluate trained recommenders on the same holdout users and ranking contexts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev

import torch

from environment import RecommendationEnv, State
from evaluation import SHARED_STATE_STEPS, TOP_K, ScoreItems, evaluate_policy, evaluate_shared_ranking
from rl_core import ActorCriticNetwork, encode_state, load_checkpoint
from train import split_users


ROOT = Path(__file__).resolve().parent
ALGORITHMS = ("actor_critic", "ppo", "trpo")
BASELINES = ("random_uniform", "greedy_oracle")
TRAINING_SEEDS = (42, 43, 44, 45, 46)
MEASURES = (
    "mean_episode_return", "mean_step_reward", "mean_expected_step_reward",
    "ndcg_at_10", "shared_state_ndcg_at_10", "category_diversity_at_10",
    "shared_state_category_diversity_at_10", "category_coverage", "mean_session_category_coverage",
    "item_coverage", "mean_action_interest", "mean_action_quality", "mean_action_fatigue",
)
BUDGET_FIELDS = ("hidden_size", "horizon", "updates", "episodes_per_update", "environment_steps",
                 "gamma", "entropy_coef", "torch_version")


def model_scorer(model: ActorCriticNetwork) -> ScoreItems:
    @torch.inference_mode()
    def score(env: RecommendationEnv, state: State) -> dict[str, float]:
        observation, mask = encode_state(env, state)
        values = model.policy_logits(observation, mask).tolist()
        return dict(zip(env.item_ids, values))

    return score


def uniform_scorer(seed: int) -> ScoreItems:
    rng = Random(seed)

    def score(env: RecommendationEnv, state: State) -> dict[str, float]:
        return {item_id: rng.random() for item_id in env.available_items()}

    return score


def oracle_score(env: RecommendationEnv, state: State) -> dict[str, float]:
    return env.relevance()


def summarize(rows: list[dict]) -> list[dict]:
    results = []
    for policy in (*ALGORITHMS, *BASELINES):
        runs = [row for row in rows if row["policy"] == policy]
        aggregate = {"policy": policy, "runs": len(runs)}
        for metric in MEASURES:
            values = [row[metric] for row in runs]
            aggregate[f"{metric}_mean"] = mean(values)
            aggregate[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        results.append(aggregate)
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_checkpoints(
    env: RecommendationEnv, user_ids: list[str], args: argparse.Namespace,
) -> tuple[list[dict], dict]:
    dataset_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    budget = None
    settings = {}
    rows = []
    for seed in args.seeds:
        seed_path = args.seed42_dir if seed == 42 else args.seed_runs / str(seed)
        for algorithm in ALGORITHMS:
            run = seed_path / algorithm
            checkpoint = run / "checkpoint.pt"
            trainer = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            expected = {"algorithm": algorithm, "seed": seed, "split_seed": args.split_seed,
                        "dataset_sha256": dataset_hash, "evaluation_users": len(user_ids)}
            if any(trainer[field] != value for field, value in expected.items()):
                raise ValueError(f"Checkpoint provenance disagrees with the evaluation protocol: {run}")
            run_budget = {name: trainer[name] for name in BUDGET_FIELDS}
            if budget is not None and run_budget != budget:
                raise ValueError(f"Training budget or shared settings differ: {run}")
            budget = run_budget
            run_settings = {key: trainer[key] for key in ("actor_lr", "critic_lr", "algorithm_options")}
            if algorithm in settings and settings[algorithm] != run_settings:
                raise ValueError(f"Algorithm settings changed across seeds: {run}")
            settings[algorithm] = run_settings

            score = model_scorer(load_checkpoint(checkpoint, env))
            rollouts = evaluate_policy(env, user_ids, score, feedback_seed=args.feedback_seed)
            shared = evaluate_shared_ranking(env, user_ids, score, context_seed=args.context_seed)
            if (trainer["evaluation_seed"] == args.feedback_seed and
                    rollouts["mean_episode_return"] != trainer["final_holdout_mean_episode_return"]):
                raise ValueError(f"Greedy episode rewards differ from the training summary: {run}")
            resolved = checkpoint.resolve()
            display_path = resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved
            rows.append({"policy": algorithm, "training_seed": seed, "checkpoint": str(display_path),
                         **rollouts, **shared})
            print(f"{algorithm:12s} seed {seed}: reward={rollouts['mean_step_reward']:.4f}, "
                  f"NDCG@10={rollouts['ndcg_at_10']:.4f}", flush=True)

    for baseline in BASELINES:
        def scorer() -> ScoreItems:
            return oracle_score if baseline == "greedy_oracle" else uniform_scorer(args.random_seed)

        rollouts = evaluate_policy(env, user_ids, scorer(), feedback_seed=args.feedback_seed)
        shared = evaluate_shared_ranking(env, user_ids, scorer(), context_seed=args.context_seed)
        rows.append({"policy": baseline, "training_seed": None, "checkpoint": None, **rollouts, **shared})
        print(f"{baseline:14s} reward={rollouts['mean_step_reward']:.4f}, "
              f"NDCG@10={rollouts['ndcg_at_10']:.4f}", flush=True)

    protocol = {
        "dataset_sha256": dataset_hash, "training_seeds": args.seeds,
        "split_seed": args.split_seed, "feedback_seed": args.feedback_seed,
        "context_seed": args.context_seed, "random_baseline_seed": args.random_seed,
        "top_k": TOP_K, "holdout_user_ids": user_ids,
        "shared_ranking_steps": [step for step in SHARED_STATE_STEPS if step < env.horizon],
        "training_budget": budget, "algorithm_settings": settings,
    }
    return rows, protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "simulation_data.json")
    parser.add_argument("--seed42-dir", type=Path, default=ROOT / "artifacts" / "part3")
    parser.add_argument("--seed-runs", type=Path, default=ROOT / "artifacts" / "part5" / "seeds")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "part5")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(TRAINING_SEEDS))
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--feedback-seed", type=int, default=2027)
    parser.add_argument("--context-seed", type=int, default=31415)
    parser.add_argument("--random-seed", type=int, default=2028)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("training seeds must be distinct")

    torch.set_num_threads(1)
    env = RecommendationEnv.from_json(args.data)
    _, evaluation_users = split_users(env, args.split_seed)
    rows, protocol = evaluate_checkpoints(env, evaluation_users, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_seed_metrics.csv", rows)
    write_csv(args.output_dir / "aggregate_metrics.csv", summarize(rows))
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
