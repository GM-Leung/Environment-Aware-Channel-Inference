import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class VE_MultimodalityMMW(nn.Module):
    def __init__(self, channel_shape=(16, 64), image_size=128):
        super().__init__()
        self.channel_shape = tuple(channel_shape)
        nr, nt = self.channel_shape
        if nr % 8 or nt % 8 or image_size < 8 or image_size % 8:
            raise ValueError("CSI dimensions must be multiples of 8 and image size a positive multiple of 8.")
        feature_dim = 2 * nr * nt

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.gpsEnc_fc1 = nn.Linear(128, 4096)
        self.gpsEnc_fc2 = nn.Linear(4096, feature_dim)

        self.camEnc_conv1 = nn.Conv2d(3, 8, kernel_size=4, stride=2, padding=1)
        self.camEnc_conv2 = nn.Conv2d(8, 16, kernel_size=4, stride=2, padding=1)
        self.camEnc_conv3 = nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1)
        self.flatten = nn.Flatten()
        self.camEnc_mlp = nn.Linear(32 * (image_size // 8) ** 2, feature_dim)

        self.pointEnc_conv1 = nn.Conv1d(3, 128, 1)
        self.pointEnc_conv2 = nn.Conv1d(128, 128, 1)
        self.pointEnc_conv3 = nn.Conv1d(128, 512, 1)
        self.pointEnc_mlp = nn.Linear(512, feature_dim)

        self.emerged = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=4, batch_first=False)
        self.fc_mu = nn.Conv2d(2, 2, kernel_size=3, stride=1, padding=1)
        self.fc_logvar = nn.Conv2d(2, 2, kernel_size=3, stride=1, padding=1)

    def pos_embedding(self, coords, embed_dim=128):
        device = coords.device
        x, y = coords[:, 0] * 1000, coords[:, 1] * 1000
        freqs = torch.pow(10000, torch.linspace(0, 1, embed_dim // 4, dtype=torch.float32)).to(device)
        x_enc = torch.cat([torch.sin(x.unsqueeze(1) / freqs), torch.cos(x.unsqueeze(1) / freqs)], dim=1)
        y_enc = torch.cat([torch.sin(y.unsqueeze(1) / freqs), torch.cos(y.unsqueeze(1) / freqs)], dim=1)

        return torch.cat([x_enc, y_enc], dim=1)

    def encode_image(self, image):

        h_image = F.relu(self.camEnc_conv1(image))
        h_image = F.relu(self.camEnc_conv2(h_image))
        h_image = F.relu(self.camEnc_conv3(h_image))
        h_image = self.flatten(h_image)
        return F.relu(self.camEnc_mlp(h_image))

    def encode_gps(self, gps):
        h_gps = F.relu(self.gpsEnc_fc1(gps))
        return F.relu(self.gpsEnc_fc2(h_gps))

    def encode_points(self, pc):
        h_pc = F.relu(self.pointEnc_conv1(pc))
        h_pc = F.relu(self.pointEnc_conv2(h_pc))
        h_pc = F.relu(self.pointEnc_conv3(h_pc))
        h_pc = torch.max(h_pc, dim=-1)[0]
        return F.relu(self.pointEnc_mlp(h_pc))

    def encode_joint(self, image, gps, pc, vehicle_view=None):
        tokens = [self.encode_image(image), self.encode_gps(gps), self.encode_points(pc)]
        if vehicle_view is not None:
            tokens.extend([self.encode_image(vehicle_view[0]), self.encode_points(vehicle_view[1])])
        stacked_feature = torch.stack(tokens, dim=0)
        attn_output, _ = self.emerged(stacked_feature, stacked_feature, stacked_feature)
        emerged_feature = F.relu(attn_output.mean(dim=0))
        emerged_feature = emerged_feature.view(-1, 2, *self.channel_shape)
        mu = self.fc_mu(emerged_feature)
        logvar = self.fc_logvar(emerged_feature)
        return mu, logvar

    def encode_batch(self, batch):
        """Only the vehicle XY position and sensor views enter the prior."""
        gps = self.pos_embedding(batch["target_gps"][:, :2])
        vehicle_view = None
        if "cav_image" in batch:
            vehicle_view = (batch["cav_image"], batch["cav_points"].transpose(1, 2))
        return self.encode_joint(batch["image"], gps, batch["points"].transpose(1, 2), vehicle_view)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, image, gps, pc):
        mu, logvar = self.encode_joint(image, gps, pc)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar
