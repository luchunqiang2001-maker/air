"""RGB adaptation of EMVD-main/structure.py. State is the reconstructed fusion frame."""
import torch
from torch import nn
import torch.nn.functional as F


def cnn(cin, cout, gate=False):
    ops = [nn.Conv2d(cin, 16, 3, padding=1), nn.ReLU(),
           nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
           nn.Conv2d(16, cout, 3, padding=1)]
    return nn.Sequential(*ops, *([nn.Sigmoid()] if gate else []))


class Scale(nn.Module):
    def __init__(self, coarse):
        super().__init__()
        self.fusion = cnn(4 if coarse else 5, 1, True)
        self.denoise = cnn(16 if coarse else 19, 12)

    def forward(self, prev, cur, var, guide=None):
        ll = cur[:, :3]
        diff = (ll - prev[:, :3]).abs()
        extra_gate, extra_image = ([], []) if guide is None else ([guide[0]], [guide[1]])
        gamma = self.fusion(torch.cat([diff, *extra_gate, var], 1))
        fused = torch.lerp(prev, cur, gamma)
        sigma = ((1 - gamma).square() + gamma.square()) * var
        den = self.denoise(torch.cat([fused, *extra_image, ll, sigma], 1))
        return gamma, fused, den, sigma


class MainDenoise(nn.Module):
    def __init__(self, variance="fixed", v0=0.001):
        super().__init__()
        self.variance, self.v0 = variance, v0
        self.ct = nn.Conv2d(3, 3, 1, bias=False)
        self.cti = nn.Conv2d(3, 3, 1, bias=False)
        # Orthonormal intensity and two chromatic axes, independent inverse weights.
        m = F.normalize(torch.tensor([[1., 1., 1.], [1., 0., -1.], [1., -2., 1.]]))
        with torch.no_grad():
            self.ct.weight.copy_(m[:, :, None, None])
            self.cti.weight.copy_(m.T[:, :, None, None])
        haar = torch.tensor([[1., 1.], [1., -1.]]) / 2**0.5
        self.analysis = nn.Parameter(haar.clone())
        self.synthesis = nn.Parameter(haar.clone())
        self.vd, self.md1, self.md0 = Scale(True), Scale(False), Scale(False)
        self.refine = cnn(25, 1, True)

    def inverse_loss(self):
        a = self.ct.weight.flatten(1) @ self.cti.weight.flatten(1)
        b = self.analysis @ self.synthesis.T
        return sum((x - torch.eye(len(x), device=x.device)).square().sum() for x in (a, b))

    @staticmethod
    def kernel(w):
        # Outer products reproduce horizontal then vertical filtering: LL, HL, LH, HH.
        return torch.einsum("ix,jy->ijyx", w, w).reshape(4, 1, 2, 2)

    def ft(self, x):
        b, c, h, w = x.shape
        y = F.conv2d(x.reshape(b*c, 1, h, w), self.kernel(self.analysis), stride=2)
        return y.view(b, c, 4, h//2, w//2).transpose(1, 2).reshape(b, 4*c, h//2, w//2)

    def fti(self, x):
        b, _, h, w = x.shape
        y = x.reshape(b, 4, 3, h, w).transpose(1, 2).reshape(b*3, 4, h, w)
        return F.conv_transpose2d(y, self.kernel(self.synthesis), stride=2).view(b, 3, 2*h, 2*w)

    def pyramid(self, x):
        a = self.ft(self.ct(x))
        b = self.ft(a[:, :3])
        return self.ft(b[:, :3]), b, a

    def step(self, frame, state=None):
        h, w = frame.shape[-2:]
        pad = (0, -w % 8, 0, -h % 8)
        current = self.pyramid(F.pad(frame, pad, mode="replicate"))
        history = current if state is None else self.pyramid(F.pad(state, pad, mode="replicate"))
        guide = None
        for layer, old, now in zip((self.vd, self.md1, self.md0), history, current):
            if self.variance == "proxy":
                energy = (now[:, :3] - old[:, :3]).square().mean(1, keepdim=True)
                var = F.avg_pool2d(energy, 3, 1, 1, count_include_pad=False)
            else:
                var = torch.full_like(now[:, :1], self.v0)
            gamma, fused, den, sigma = layer(old, now, var, guide)
            if layer is not self.md0:
                guide = F.interpolate(gamma, scale_factor=2), self.fti(den)
        omega = self.refine(torch.cat([fused, den, sigma], 1))
        restored = self.cti(self.fti(torch.lerp(den, fused, omega)))
        next_state = self.cti(self.fti(fused))
        return restored[..., :h, :w], next_state[..., :h, :w]

    def forward(self, clip):
        state, out = None, []
        for frame in clip.unbind(1):
            result, state = self.step(frame, state)
            out.append(result)
        return torch.stack(out, 1)
