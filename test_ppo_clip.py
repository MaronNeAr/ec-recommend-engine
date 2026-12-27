import unittest

import torch

from algorithms.ppo import ppo_clip_loss


class PPOClipLossTest(unittest.TestCase):
    def test_clipping_depends_on_advantage_sign_and_changes_the_gradient(self):
        old_log_probs = torch.full((5,), 0.4, dtype=torch.float64).log()
        new_log_probs = torch.tensor([0.6, 0.2, 0.2, 0.6, 0.44], dtype=torch.float64).log()
        new_log_probs.requires_grad_()
        advantages = torch.tensor([2.0, -2.0, 2.0, -2.0, 2.0], dtype=torch.float64)

        loss, clip_fraction = ppo_clip_loss(new_log_probs, old_log_probs, advantages, 0.2)

        # Ratios [1.5, 0.5, 0.5, 1.5, 1.1] yield selected terms [2.4, -1.6, 1, -3, 2.2].
        # The first two terms are constant in the new log-probability after clipping.
        self.assertAlmostEqual(loss.item(), -0.2)
        self.assertAlmostEqual(clip_fraction.item(), 2 / 5)
        loss.backward()
        expected_gradient = torch.tensor([0.0, 0.0, -0.2, 0.6, -0.44], dtype=torch.float64)
        torch.testing.assert_close(new_log_probs.grad, expected_gradient)

    def test_equal_bounds_and_zero_advantage_do_not_trigger_clipping(self):
        old_log_probs = torch.full((4,), 0.5, dtype=torch.float64).log()
        new_log_probs = torch.tensor([0.75, 0.25, 0.875, 0.125], dtype=torch.float64).log()
        new_log_probs.requires_grad_()
        advantages = torch.tensor([2.0, -2.0, 0.0, 0.0], dtype=torch.float64)

        loss, clip_fraction = ppo_clip_loss(new_log_probs, old_log_probs, advantages, 0.5)

        # Terms are [3, -1, 0, 0]. Equal bounds and zero-advantage outliers are ties.
        self.assertAlmostEqual(loss.item(), -0.5)
        self.assertEqual(clip_fraction.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(new_log_probs.grad[2:], torch.zeros(2, dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
