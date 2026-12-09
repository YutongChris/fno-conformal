"""1D Fourier Neural Operator (Li et al., ICLR 2021), with optional dropout for MC dropout."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """Multiply the lowest `modes` Fourier coefficients by learned complex weights."""

    def __init__(self, in_ch, out_ch, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_ch * out_ch)
        self.weight = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes, dtype=torch.cfloat))

    def forward(self, x):  # x: (B, C, N)
        N = x.shape[-1]
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(x.shape[0], self.weight.shape[1], N // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes] = torch.einsum("bix,iox->box", x_ft[:, :, :self.modes], self.weight)
        return torch.fft.irfft(out_ft, n=N, dim=-1)


class FNO1d(nn.Module):
    """Maps a(x) on a uniform grid of [0,1) to u(x, T) on the same grid.

    Input (B, N) -> output (B, N). The grid coordinate x is appended as a second input channel.
    """

    def __init__(self, modes=16, width=64, n_layers=4, dropout=0.0):
        super().__init__()
        self.lift = nn.Linear(2, width)
        self.spectral = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.proj1 = nn.Linear(width, 128)
        self.proj2 = nn.Linear(128, 1)

    def forward(self, a):
        B, N = a.shape
        x = torch.linspace(0, 1, N + 1, device=a.device)[:-1].expand(B, N)
        h = self.lift(torch.stack([a, x], dim=-1))       # (B, N, W)
        h = h.permute(0, 2, 1)                            # (B, W, N)
        for i, (sc, pw) in enumerate(zip(self.spectral, self.pointwise)):
            h = sc(h) + pw(h)
            if i < len(self.spectral) - 1:
                h = self.dropout(F.gelu(h))
        h = h.permute(0, 2, 1)                            # (B, N, W)
        h = self.dropout(F.gelu(self.proj1(h)))
        return self.proj2(h).squeeze(-1)


def relative_l2(pred, target):
    """Per-sample relative L2 error, averaged over the batch."""
    num = torch.linalg.norm(pred - target, dim=-1)
    den = torch.linalg.norm(target, dim=-1)
    return (num / den).mean()


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    # MPS (Apple) is not used by default: complex einsum/FFT support there is incomplete.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
