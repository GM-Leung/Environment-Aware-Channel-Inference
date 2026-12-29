import torch
import torch.nn as nn


ARCHITECTURE = "mmw-unet-3level-v3"


class TimeBlock(nn.Module):
    """Project the time embedding before two convolutions and a residual addition."""

    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.fc = nn.Linear(time_emb_dim, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU()
        self.shortcut = (nn.Identity() if in_channels == out_channels
                         else nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x, temb):
        x = x + self.fc(temb)[:, :, None, None]
        residual = self.shortcut(x)
        x = self.act(self.bn1(self.conv1(x)))
        return self.act(self.bn2(self.conv2(x))) + residual


class MiniUnet(nn.Module):
    """Three encoder blocks, one bottleneck and three decoder blocks (Fig. 4)."""

    def __init__(self, in_channels=2, out_channels=2, base_channels=64):
        super().__init__()
        c = self.base_channels = base_channels
        self.conv_in = nn.Conv2d(in_channels, c, 3, padding=1)
        self.down1 = TimeBlock(c, 2 * c, c)
        self.down2 = TimeBlock(2 * c, 4 * c, c)
        self.down3 = TimeBlock(4 * c, 8 * c, c)
        self.maxpool1 = nn.MaxPool2d(2)
        self.maxpool2 = nn.MaxPool2d(2)
        self.maxpool3 = nn.MaxPool2d(2)
        self.middle = TimeBlock(8 * c, 8 * c, c)
        self.up1 = TimeBlock(16 * c, 4 * c, c)
        self.up2 = TimeBlock(8 * c, 2 * c, c)
        self.up3 = TimeBlock(4 * c, c, c)
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.upsample2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.upsample3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_out = nn.Conv2d(c, out_channels, 3, padding=1)

    def time_emb(self, t, dim):
        t = t * 1000.0
        half_dim = dim // 2
        freqs = torch.pow(10000, torch.linspace(0, 1, half_dim)).to(t.device)
        emb = torch.cat([torch.sin(t[:, None] / freqs), torch.cos(t[:, None] / freqs)], dim=-1)
        if emb.shape[1] < dim:
            emb = torch.nn.functional.pad(emb, (0, dim - emb.shape[1]))
        return emb

    def forward(self, x, t):
        height, width = x.shape[-2:]
        if height % 8 or width % 8:
            raise ValueError(f"Three-level MiniUnet requires multiples of 8, got {height}x{width}.")
        temb = self.time_emb(t, self.base_channels)
        # Each skip is the output of a complete encoder block, including pooling.
        skip1 = self.maxpool1(self.down1(self.conv_in(x), temb))
        skip2 = self.maxpool2(self.down2(skip1, temb))
        skip3 = self.maxpool3(self.down3(skip2, temb))
        x = self.middle(skip3, temb)
        # Fig. 4 concatenates the matching skip before the convolutions and upsampling.
        x = self.upsample1(self.up1(torch.cat([x, skip3], dim=1), temb))
        x = self.upsample2(self.up2(torch.cat([x, skip2], dim=1), temb))
        x = self.upsample3(self.up3(torch.cat([x, skip1], dim=1), temb))
        return self.conv_out(x)


def integrate(flow, initial, n_steps=7, solver="ab2"):
    """Uniform forward Euler or AB2 with one Euler startup step."""
    if solver not in ("ab2", "euler"):
        raise ValueError(f"Unknown solver: {solver}")
    if n_steps < 1:
        raise ValueError("n_steps must be positive.")
    state = initial
    h = 1.0 / n_steps
    previous = None
    for k in range(n_steps):
        t = initial.new_full((initial.shape[0],), k * h)
        velocity = flow(state, t)
        update = velocity if solver == "euler" or k == 0 else 1.5 * velocity - 0.5 * previous
        state = state + h * update
        previous = velocity
    return state
