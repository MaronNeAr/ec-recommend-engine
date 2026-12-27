"""Shared policy, state encoding, rollout data, and checkpoint loading."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor, nn

from environment import RecommendationEnv, State


class CatalogPolicy(nn.Module):
    """Score items with shared preference, fatigue, and quality coefficients."""

    def __init__(self, env: RecommendationEnv, hidden_size: int) -> None:
        super().__init__()
        self.num_categories = len(env.categories)
        category_indices = {category: index for index, category in enumerate(env.categories)}
        items = [env.items[item_id] for item_id in env.item_ids]
        self.register_buffer(
            "item_categories", torch.tensor([category_indices[item.category] for item in items]),
            persistent=False,
        )
        self.register_buffer(
            "item_quality", torch.tensor([item.quality - 0.65 for item in items]), persistent=False,
        )
        self.network = _mlp(_observation_size(env), hidden_size, self.num_categories + 3)
        nn.init.orthogonal_(self.network[-1].weight, gain=0.01)

    def forward(self, observations: Tensor) -> Tensor:
        n = self.num_categories
        interests = observations[..., :n] - 0.5
        fatigue = observations[..., n:2 * n]
        outputs = self.network(observations)
        category_scores = outputs[..., :n] + outputs[..., n:n + 1] * interests
        category_scores = category_scores + outputs[..., n + 1:n + 2] * fatigue
        return category_scores[..., self.item_categories] + outputs[..., n + 2:n + 3] * self.item_quality


def _observation_size(env: RecommendationEnv) -> int:
    return 2 * len(env.categories) + 1 + len(env.item_ids)


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    layers = nn.Sequential(
        nn.Linear(inputs, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, outputs),
    )
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
    return layers


class ActorCriticNetwork(nn.Module):
    """Use separate actor and critic networks with the same input representation."""

    def __init__(self, env: RecommendationEnv, hidden_size: int = 64) -> None:
        super().__init__()
        self.actor = CatalogPolicy(env, hidden_size)
        self.critic = _mlp(_observation_size(env), hidden_size, 1)

    def policy_logits(self, observations: Tensor, masks: Tensor) -> Tensor:
        # A finite sentinel gives unavailable actions zero probability in float32.
        return self.actor(observations).masked_fill(~masks, -1e9)

    def values(self, observations: Tensor) -> Tensor:
        return self.critic(observations).squeeze(-1)


def encode_state(env: RecommendationEnv, state: State) -> tuple[Tensor, Tensor]:
    """Encode a nonterminal state with actions ordered by env.item_ids."""
    exposed = [item_id in state.exposed_items for item_id in env.item_ids]
    observation = torch.tensor(
        [*state.interests, *state.fatigue, state.step / env.horizon, *exposed], dtype=torch.float32,
    )
    return observation, ~torch.tensor(exposed, dtype=torch.bool)


@dataclass(frozen=True)
class RolloutBatch:
    observations: Tensor
    masks: Tensor
    actions: Tensor
    rewards: Tensor
    dones: Tensor
    old_log_probs: Tensor
    old_logits: Tensor
    old_values: Tensor
    next_values: Tensor


@torch.no_grad()
def generalized_advantages(
    batch: RolloutBatch, gamma: float, gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Compute backward GAE and value targets across complete, concatenated episodes."""
    continuation = (~batch.dones).to(batch.rewards.dtype)
    deltas = batch.rewards + gamma * continuation * batch.next_values - batch.old_values
    advantages = torch.empty_like(deltas)
    estimate = deltas.new_zeros(())
    for index in range(len(deltas) - 1, -1, -1):
        estimate = deltas[index] + gamma * gae_lambda * continuation[index] * estimate
        advantages[index] = estimate
    return advantages, advantages + batch.old_values


def catalog_fingerprint(env: RecommendationEnv) -> str:
    item_fields = [(item.item_id, item.category, item.quality)
                   for item in (env.items[item_id] for item_id in env.item_ids)]
    signature = [env.categories, item_fields]
    return hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_checkpoint(path: str | Path, env: RecommendationEnv) -> ActorCriticNetwork:
    """Restore a trained policy for a matching simulator catalog and horizon."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format")
    if checkpoint["catalog_fingerprint"] != catalog_fingerprint(env) or checkpoint["horizon"] != env.horizon:
        raise ValueError("Checkpoint catalog or session length does not match the environment")
    model = ActorCriticNetwork(env, checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["model"])
    return model.eval()
