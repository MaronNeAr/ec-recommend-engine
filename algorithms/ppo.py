"""PPO-Clip for the simulator's masked categorical recommendation policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributions import Categorical
from torch.nn.utils import clip_grad_norm_

from rl_core import generalized_advantages

if TYPE_CHECKING:
    from rl_core import ActorCriticNetwork, RolloutBatch


def ppo_clip_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从同一批 (状态, 动作) 的对数概率和固定优势计算 PPO 策略损失及实际裁剪比例。"""
    # 对数概率相减再取指数，得到每个采样动作的新旧概率比。
    ratio = (new_log_probs - old_log_probs).exp()
    # 未裁剪的代理收益允许概率比按原值缩放优势。
    unclipped = ratio * advantages
    # 把概率比限制在 [1−ε, 1+ε]，构造同一批样本的保守候选。
    clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    # 先乘带符号的优势，再比较两支，负优势会反转大小关系。
    clipped = clipped_ratio * advantages
    # 逐样本取较小的代理收益，取负均值以交给最小化优化器。
    loss = -torch.minimum(unclipped, clipped).mean()
    # 只统计裁剪支严格低于原分支的样本，平局不改变目标。
    clip_fraction = (clipped < unclipped).float().mean()
    # 损失保留对新策略的梯度，比例作为本小批次的诊断值。
    return loss, clip_fraction


def update(
    model: ActorCriticNetwork,
    batch: RolloutBatch,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    *,
    gamma: float,
    entropy_coef: float,
    rng: torch.Generator,
    epochs: int = 4,
    minibatch_size: int = 128,
    clip_epsilon: float = 0.2,
    gae_lambda: float = 0.95,
) -> dict[str, float]:
    """Fit the policy and value function over several passes through one on-policy batch."""
    sample_count = batch.actions.numel()
    if sample_count == 0 or epochs < 1 or minibatch_size < 1:
        raise ValueError("PPO needs a nonempty batch, positive epochs and a positive minibatch size.")
    if not 0.0 < clip_epsilon < 1.0 or not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("PPO clip epsilon must be in (0, 1) and GAE lambda in [0, 1].")

    with torch.no_grad():
        advantages, value_targets = generalized_advantages(batch, gamma, gae_lambda)
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
        old_log_probs = batch.old_log_probs.detach()

    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    clip_fraction_sum = 0.0
    for _ in range(epochs):
        ordering = torch.randperm(sample_count, generator=rng)
        for indices in ordering.split(minibatch_size):
            observations = batch.observations[indices]
            logits = model.policy_logits(observations, batch.masks[indices])
            policy = Categorical(logits=logits)
            # 同一状态和动作的旧对数概率及优势在本轮采样之后保持固定。
            policy_loss, clip_fraction = ppo_clip_loss(
                policy.log_prob(batch.actions[indices]),
                old_log_probs[indices],
                advantages[indices],
                clip_epsilon,
            )
            actor_loss = policy_loss - entropy_coef * policy.entropy().mean()
            actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            clip_grad_norm_(model.actor.parameters(), max_norm=0.5)
            actor_optimizer.step()

            value_error = model.values(observations) - value_targets[indices]
            value_loss = 0.5 * value_error.square().mean()
            critic_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            clip_grad_norm_(model.critic.parameters(), max_norm=0.5)
            critic_optimizer.step()

            count = indices.numel()
            policy_loss_sum += policy_loss.item() * count
            value_loss_sum += value_loss.item() * count
            # 末尾小批次可能较短，按每批实有的样本数汇总比例。
            clip_fraction_sum += clip_fraction.item() * count

    total_samples = sample_count * epochs
    return {
        "policy_loss": policy_loss_sum / total_samples,
        "value_loss": value_loss_sum / total_samples,
        "ppo_clip_fraction": clip_fraction_sum / total_samples,
    }
