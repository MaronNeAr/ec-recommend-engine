"""Train Actor-Critic, PPO, or TRPO in the recommendation simulator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import mean

import torch
from torch import Tensor

from algorithms import actor_critic, ppo, trpo
from environment import RecommendationEnv
from rl_core import ActorCriticNetwork, RolloutBatch, catalog_fingerprint, encode_state


ROOT = Path(__file__).resolve().parent
UPDATES = {"actor_critic": actor_critic.update, "ppo": ppo.update, "trpo": trpo.update}
SETTINGS = {
    "actor_critic": {"actor_lr": 0.001, "critic_lr": 0.001, "options": {}},
    "ppo": {"actor_lr": 0.001, "critic_lr": 0.001, "options": {
        "epochs": 4, "minibatch_size": 128, "clip_epsilon": 0.2, "gae_lambda": 0.95,
    }},
    "trpo": {"actor_lr": None, "critic_lr": 0.001, "options": {
        "max_kl": 0.01, "damping": 0.1, "cg_steps": 10, "backtrack_steps": 10,
        "backtrack_ratio": 0.5, "gae_lambda": 0.95, "value_epochs": 4, "minibatch_size": 128,
    }},
}


def split_users(env: RecommendationEnv, split_seed: int) -> tuple[list[str], list[str]]:
    users = sorted(env.users)
    if len(users) < 2:
        raise ValueError("Training needs at least two virtual users for a disjoint holdout")
    Random(split_seed).shuffle(users)
    evaluation_count = max(1, len(users) // 5)
    return users[evaluation_count:], users[:evaluation_count]


@torch.no_grad()
def collect_rollout(
    env: RecommendationEnv, model: ActorCriticNetwork, users: list[str],
    episodes: int, gamma: float, simulation_rng: Random, action_rng: torch.Generator,
) -> tuple[RolloutBatch, dict[str, float]]:
    observations: list[Tensor] = []
    masks: list[Tensor] = []
    old_logits: list[Tensor] = []
    action_ids: list[int] = []
    rewards: list[int] = []
    dones: list[bool] = []
    returns: list[float] = []
    discounted_returns: list[float] = []
    for _ in range(episodes):
        state = env.reset(simulation_rng.choice(users), seed=simulation_rng.getrandbits(64))
        episode_return = discounted_return = 0.0
        done = False
        while not done:
            observation, mask = encode_state(env, state)
            logits = model.policy_logits(observation, mask)
            action = int(torch.multinomial(logits.softmax(dim=-1), 1, generator=action_rng).item())
            discounted_weight = gamma ** state.step
            state, reward, done = env.step(env.item_ids[action])

            observations.append(observation)
            masks.append(mask)
            old_logits.append(logits)
            action_ids.append(action)
            rewards.append(reward)
            dones.append(done)
            episode_return += reward
            discounted_return += discounted_weight * reward
        returns.append(episode_return)
        discounted_returns.append(discounted_return)

    obs = torch.stack(observations)
    logits = torch.stack(old_logits)
    actions = torch.tensor(action_ids, dtype=torch.long)
    terminal = torch.tensor(dones, dtype=torch.bool)
    log_probs = logits.log_softmax(dim=-1)
    values = model.values(obs)
    next_values = torch.zeros_like(values)
    next_values[:-1] = torch.where(terminal[:-1], 0.0, values[1:])
    batch = RolloutBatch(
        observations=obs, masks=torch.stack(masks), actions=actions,
        rewards=torch.tensor(rewards, dtype=torch.float32), dones=terminal,
        old_log_probs=log_probs.gather(1, actions[:, None]).squeeze(1), old_logits=logits,
        old_values=values, next_values=next_values,
    )
    return batch, {
        "mean_episode_return": mean(returns),
        "mean_discounted_return": mean(discounted_returns),
        "mean_step_reward": mean(rewards),
        "mean_policy_entropy": float(-(log_probs.exp() * log_probs).sum(dim=-1).mean()),
    }


@torch.no_grad()
def evaluate(env: RecommendationEnv, model: ActorCriticNetwork, users: list[str], seed: int) -> float:
    """Return mean clicks over one seeded greedy session per holdout user."""
    rng = Random(seed)
    returns = []
    for user in users:
        state = env.reset(user, seed=rng.getrandbits(64))
        total = 0
        done = False
        while not done:
            observation, mask = encode_state(env, state)
            action = int(model.policy_logits(observation, mask).argmax().item())
            state, reward, done = env.step(env.item_ids[action])
            total += reward
        returns.append(total)
    return mean(returns)


def train_algorithm(env: RecommendationEnv, name: str, args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    model = ActorCriticNetwork(env, args.hidden_size)
    settings = SETTINGS[name]
    actor_optimizer = (
        torch.optim.Adam(model.actor.parameters(), lr=settings["actor_lr"])
        if settings["actor_lr"] is not None else None
    )
    critic_optimizer = torch.optim.Adam(model.critic.parameters(), lr=settings["critic_lr"])
    simulation_rng = Random(args.seed)
    action_rng = torch.Generator().manual_seed(args.seed + 1)
    update_rng = torch.Generator().manual_seed(args.seed + 2)
    train_users, evaluation_users = split_users(env, args.split_seed)
    evaluation_seed = args.split_seed + 1
    initial_evaluation = evaluate(env, model, evaluation_users, evaluation_seed)
    output_dir = args.output_dir / name
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "algorithm": name,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "evaluation_seed": evaluation_seed,
        "hidden_size": args.hidden_size,
        "architecture": "catalog-feature categorical actor and separate scalar critic; two Tanh hidden layers each",
        "horizon": env.horizon,
        "items": len(env.items),
        "train_users": len(train_users),
        "evaluation_users": len(evaluation_users),
        "updates": args.updates,
        "episodes_per_update": args.episodes_per_update,
        "environment_steps": args.updates * args.episodes_per_update * env.horizon,
        "gamma": args.gamma,
        "entropy_coef": args.entropy_coef,
        "actor_lr": settings["actor_lr"],
        "critic_lr": settings["critic_lr"],
        "algorithm_options": settings["options"],
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "torch_version": str(torch.__version__),
    }
    with (output_dir / "training.csv").open("w", newline="", encoding="utf-8") as log:
        writer = None
        for iteration in range(1, args.updates + 1):
            batch, metrics = collect_rollout(
                env, model, train_users, args.episodes_per_update, args.gamma, simulation_rng, action_rng,
            )
            diagnostics = UPDATES[name](
                model, batch, actor_optimizer, critic_optimizer, gamma=args.gamma,
                entropy_coef=args.entropy_coef, rng=update_rng, **settings["options"],
            )
            row = {"update": iteration, "environment_steps": iteration * len(batch.actions),
                   **metrics, **diagnostics}
            if not all(math.isfinite(value) for value in row.values()):
                raise FloatingPointError(f"Non-finite training metric for {name} at update {iteration}")
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            if iteration == 1 or iteration % args.log_every == 0 or iteration == args.updates:
                clip_message = ""
                if name == "ppo":
                    clip_message = f" clip={diagnostics['ppo_clip_fraction']:.2%}"
                print(f"{name:12s} {iteration:4d}/{args.updates}: "
                      f"return={metrics['mean_episode_return']:.3f} "
                      f"entropy={metrics['mean_policy_entropy']:.3f}{clip_message}", flush=True)

    final_evaluation = evaluate(env, model, evaluation_users, evaluation_seed)
    metadata.update({
        "initial_holdout_mean_episode_return": initial_evaluation,
        "final_holdout_mean_episode_return": final_evaluation,
        "final_holdout_mean_step_reward": final_evaluation / env.horizon,
    })
    checkpoint = {
        "format_version": 1, "catalog_fingerprint": catalog_fingerprint(env),
        "horizon": env.horizon, "hidden_size": args.hidden_size,
        "model": model.state_dict(), "training": metadata,
    }
    torch.save(checkpoint, output_dir / "checkpoint.pt.tmp")
    (output_dir / "checkpoint.pt.tmp").replace(output_dir / "checkpoint.pt")
    (output_dir / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: holdout mean clicks {initial_evaluation:.3f} → {final_evaluation:.3f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["all", *UPDATES], default="all")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "simulation_data.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "part3")
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--episodes-per-update", type=int, default=12)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if min(args.updates, args.episodes_per_update, args.hidden_size, args.log_every) < 1:
        parser.error("Updates, episodes per update, hidden size and log interval must be positive")
    if not 0 <= args.gamma <= 1 or not math.isfinite(args.entropy_coef) or args.entropy_coef < 0:
        parser.error("Gamma must be in [0, 1] and the entropy coefficient must be finite and nonnegative")
    if not 0 <= args.seed < 2**63:
        parser.error("The training seed must be in [0, 2**63)")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env = RecommendationEnv.from_json(args.data)
    for name in (UPDATES if args.algorithm == "all" else (args.algorithm,)):
        train_algorithm(env, name, args)


if __name__ == "__main__":
    main()
