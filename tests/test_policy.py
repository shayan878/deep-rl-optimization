import unittest
import importlib.util
import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class PolicyTests(unittest.TestCase):
    def test_mask_and_permutation(self):
        import torch
        from rlopt.envs import TSP
        from rlopt.policy import AttentionActorCritic
        torch.manual_seed(2)
        model = AttentionActorCritic(32, 4, 1)
        x, mask = TSP(6).reset(7)
        x, mask = torch.from_numpy(x)[None], torch.from_numpy(mask)[None]
        p, v = model(x, mask)
        self.assertEqual(p.probs[0, 0].detach().item(), 0.0)
        perm = torch.tensor([2, 0, 4, 5, 1, 3])
        q, w = model(x[:, perm], mask[:, perm])
        torch.testing.assert_close(p.probs[:, perm], q.probs)
        torch.testing.assert_close(v, w)
        loss = -p.log_prob(torch.tensor([2])).mean() - 0.01 * p.entropy().mean() + v.square().mean()
        loss.backward()
        self.assertTrue(all(a.grad is None or torch.isfinite(a.grad).all() for a in model.parameters()))

    def test_gae_terminal(self):
        from rlopt.train import gae
        adv, target = gae([1., 2.], [0., 0.], gamma=1., lam=1.)
        np.testing.assert_allclose(adv, [3., 2.])
        np.testing.assert_allclose(target, [3., 2.])


if __name__ == "__main__":
    unittest.main()
