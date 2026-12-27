"""Trust Region Policy Optimization for a masked categorical policy."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import Parameter
from torch.nn.utils import parameters_to_vector

from rl_core import generalized_advantages

if TYPE_CHECKING:
    from rl_core import ActorCriticNetwork, RolloutBatch


def _flat_gradient(
    objective: Tensor,
    parameters: Sequence[Parameter],
    *,
    create_graph: bool = False,
    retain_graph: bool | None = None,
) -> Tensor:
    gradients = torch.autograd.grad(
        objective, parameters, create_graph=create_graph, retain_graph=retain_graph
    )
    return torch.cat([gradient.reshape(-1) for gradient in gradients])


def _conjugate_gradient(
    matvec: Callable[[Tensor], Tensor], gradient: Tensor, steps: int
) -> Tensor:
    solution = torch.zeros_like(gradient)
    residual = gradient.clone()
    direction = residual.clone()
    residual_sq = residual.dot(residual)
    tolerance = max(residual_sq.item() * 1e-10, 1e-20)

    for _ in range(steps):
        if residual_sq.item() <= tolerance:
            break
        curvature = matvec(direction)
        denominator = direction.dot(curvature)
        if not torch.isfinite(denominator) or denominator <= 0:
            break
        scale = residual_sq / denominator
        solution = solution + scale * direction
        residual = residual - scale * curvature
        next_residual_sq = residual.dot(residual)
        if not torch.isfinite(next_residual_sq):
            break
        direction = residual + (next_residual_sq / residual_sq) * direction
        residual_sq = next_residual_sq

    return solution


@torch.no_grad()
def _set_parameters(parameters: Sequence[Parameter], vector: Tensor) -> None:
    offset = 0
    for parameter in parameters:
        end = offset + parameter.numel()
        parameter.copy_(vector[offset:end].view_as(parameter))
        offset = end


def update(
    model: ActorCriticNetwork,
    batch: RolloutBatch,
    actor_optimizer: torch.optim.Optimizer | None,
    critic_optimizer: torch.optim.Optimizer,
    *,
    gamma: float,
    entropy_coef: float,
    rng: torch.Generator,
    max_kl: float = 0.01,
    damping: float = 0.1,
    cg_steps: int = 10,
    backtrack_steps: int = 10,
    backtrack_ratio: float = 0.5,
    gae_lambda: float = 0.95,
    value_epochs: int = 4,
    minibatch_size: int = 128,
) -> dict[str, float]:
    """Update the actor by a KL-constrained step and fit the critic to GAE targets."""
    if not math.isfinite(max_kl) or max_kl <= 0 or not math.isfinite(damping) or damping < 0:
        raise ValueError("TRPO requires a positive KL radius and nonnegative damping")
    if cg_steps < 1 or backtrack_steps < 1 or not 0 < backtrack_ratio < 1:
        raise ValueError("TRPO requires valid conjugate-gradient and backtracking settings")
    if value_epochs < 1 or minibatch_size < 1:
        raise ValueError("TRPO requires positive critic epochs and minibatch size")

    with torch.no_grad():
        advantages, value_targets = generalized_advantages(batch, gamma, gae_lambda)
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
        old_log_distribution = torch.log_softmax(batch.old_logits, dim=-1)
        old_distribution = old_log_distribution.exp()

    def new_log_distribution() -> Tensor:
        return torch.log_softmax(model.policy_logits(batch.observations, batch.masks), dim=-1)

    def surrogate(log_distribution: Tensor) -> Tensor:
        action_log_probs = log_distribution.gather(1, batch.actions[:, None]).squeeze(1)
        ratio = (action_log_probs - batch.old_log_probs).exp()
        legal_log_probs = log_distribution.masked_fill(~batch.masks, 0.0)
        entropy = -(log_distribution.exp() * legal_log_probs).sum(dim=-1).mean()
        return (ratio * advantages).mean() + entropy_coef * entropy

    def mean_kl(log_distribution: Tensor) -> Tensor:
        # Both policies share the mask, so only legal actions enter KL(old || new).
        log_ratio = (old_log_distribution - log_distribution).masked_fill(~batch.masks, 0.0)
        return (old_distribution * log_ratio).sum(dim=-1).mean()

    # The TRPO line search updates the actor directly. The uniform optimizer argument
    # is unused, while the critic continues to use its own gradient optimizer.
    parameters = tuple(model.actor.parameters())
    objective = surrogate(new_log_distribution())
    old_objective = objective.item()
    if not math.isfinite(old_objective):
        raise FloatingPointError("non-finite TRPO surrogate before the actor update")
    gradient = _flat_gradient(objective, parameters).detach()

    accepted = False
    attempts = 0
    final_kl = 0.0
    final_objective = old_objective
    if torch.isfinite(gradient).all() and gradient.dot(gradient).item() > 1e-20:
        kl_gradient = _flat_gradient(mean_kl(new_log_distribution()), parameters, create_graph=True)

        def damped_hessian_product(vector: Tensor) -> Tensor:
            hessian_product = _flat_gradient(kl_gradient.dot(vector), parameters, retain_graph=True)
            return hessian_product.detach() + damping * vector

        direction = _conjugate_gradient(damped_hessian_product, gradient, cg_steps)
        curvature = direction.dot(damped_hessian_product(direction)).item()
        if math.isfinite(curvature) and curvature > 0 and gradient.dot(direction).item() > 0:
            # 0.5 * step.T @ (F + damping * I) @ step is the local KL estimate.
            full_step = direction * math.sqrt(2 * max_kl / curvature)
            original = parameters_to_vector(parameters).detach().clone()
            try:
                for index in range(backtrack_steps):
                    attempts += 1
                    _set_parameters(parameters, original + (backtrack_ratio ** index) * full_step)
                    with torch.no_grad():
                        candidate_distribution = new_log_distribution()
                        candidate_kl = mean_kl(candidate_distribution).item()
                        candidate_objective = surrogate(candidate_distribution).item()
                    if (
                        math.isfinite(candidate_kl)
                        and candidate_kl <= max_kl
                        and math.isfinite(candidate_objective)
                        and candidate_objective > old_objective
                    ):
                        final_kl = max(candidate_kl, 0.0)
                        final_objective = candidate_objective
                        accepted = True
                        break
            finally:
                if not accepted:
                    _set_parameters(parameters, original)

    total_value_loss = 0.0
    total_value_samples = 0
    for _ in range(value_epochs):
        order = torch.randperm(len(batch.actions), generator=rng)
        for indices in order.split(minibatch_size):
            values = model.values(batch.observations[indices])
            value_loss = 0.5 * (values - value_targets[indices]).square().mean()
            if not torch.isfinite(value_loss):
                raise FloatingPointError("non-finite TRPO critic loss")
            critic_optimizer.zero_grad(set_to_none=True)
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 0.5, error_if_nonfinite=True)
            critic_optimizer.step()
            total_value_loss += value_loss.item() * indices.numel()
            total_value_samples += indices.numel()

    return {
        "policy_loss": -final_objective,
        "value_loss": total_value_loss / total_value_samples,
        "kl": final_kl,
        "accepted": float(accepted),
        "backtracks": float(attempts - int(accepted)),
        "surrogate_improvement": final_objective - old_objective,
    }
