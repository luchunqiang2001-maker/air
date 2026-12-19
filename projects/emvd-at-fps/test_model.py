"""Small CPU regression tests, independent of the dataset."""
import unittest
import torch
from structure import MainDenoise
from loss import haar_error


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.net = MainDenoise()

    def test_transforms(self):
        x = torch.rand(2,3,24,32)
        y = self.net.cti(self.net.fti(self.net.ft(self.net.ct(x))))
        torch.testing.assert_close(x, y)
        self.assertLess(self.net.inverse_loss().item(), 1e-10)
        self.assertAlmostEqual(haar_error(x*0).item(), .0035, places=6)

    def test_history(self):
        self.net.variance = "proxy"
        x = torch.rand(2,3,3,21,29,requires_grad=True)
        result = self.net(x)
        y, state = self.net.step(x[:,0])
        torch.testing.assert_close(state, x[:,0])
        self.assertFalse(torch.allclose(y, state))
        torch.testing.assert_close(y, result[:,0])
        torch.testing.assert_close(self.net.step(x[:,1],state)[0],result[:,1])
        result[:,-1].mean().backward()
        self.assertGreater(x.grad[:,0].abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
