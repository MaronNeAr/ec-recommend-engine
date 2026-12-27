"""One-step advantage Actor-Critic with separate policy and value updates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

if TYPE_CHECKING:
    from rl_core import ActorCriticNetwork, RolloutBatch


def update(
    model: ActorCriticNetwork,
    batch: RolloutBatch,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    *,
    gamma: float,
    entropy_coef: float,
    rng: torch.Generator,
) -> dict[str, float]:
    """Apply one update using a batch of transitions from the current policy."""
    values = model.values(batch.observations)
    with torch.no_grad():
        # A completed session has no future rewards to bootstrap.
        future_values = torch.where(batch.dones, 0.0, batch.next_values)
        targets = batch.rewards + gamma * future_values
        advantages = targets - values

    policy = Categorical(logits=model.policy_logits(batch.observations, batch.masks))
    # The TD error weights the action gradient independently of the critic.
    policy_loss = -(policy.log_prob(batch.actions) * advantages).mean()
    policy_loss -= entropy_coef * policy.entropy().mean()
    value_loss = 0.5 * F.mse_loss(values, targets)

    actor_optimizer.zero_grad(set_to_none=True)
    policy_loss.backward()
    clip_grad_norm_(model.actor.parameters(), 0.5)
    actor_optimizer.step()

    critic_optimizer.zero_grad(set_to_none=True)
    value_loss.backward()
    clip_grad_norm_(model.critic.parameters(), 0.5)
    critic_optimizer.step()

    return {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "mean_abs_td_error": advantages.abs().mean().item(),
    }
