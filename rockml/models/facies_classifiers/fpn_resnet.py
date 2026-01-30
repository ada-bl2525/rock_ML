import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()


class ResNetFPN(nn.Module):
    def __init__(self, out_channels=256):
        super().__init__()

        backbone = resnet18(weights="IMAGENET1K_V1")

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )

        self.layer1 = backbone.layer1  # C2
        self.layer2 = backbone.layer2  # C3
        self.layer3 = backbone.layer3  # C4

        # lateral convs
        self.lat2 = nn.Conv2d(64,  out_channels, 1)
        self.lat3 = nn.Conv2d(128, out_channels, 1)
        self.lat4 = nn.Conv2d(256, out_channels, 1)

        # smooth convs
        self.smooth2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.smooth4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, x):
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4,
                                           size=c3.shape[-2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3,
                                           size=c2.shape[-2:], mode="nearest")

        p2 = self.smooth2(p2)
        p3 = self.smooth3(p3)
        p4 = self.smooth4(p4)

        return p2, p3, p4


class PrototypeHead(nn.Module):
    def __init__(self, embed_dim, num_classes, proto_per_class=3):
        super().__init__()
        self.num_classes = num_classes
        self.proto_per_class = proto_per_class

        self.prototypes = nn.Parameter(
            torch.randn(num_classes * proto_per_class, embed_dim)
        )

    def forward(self, z):
        # z: [B, D]
        # prototypes: [C*K, D]
        dists = torch.cdist(z, self.prototypes)  # [B, C*K]
        dists = dists.view(z.size(0), self.num_classes, self.proto_per_class)
        logits = -dists.min(dim=2)[0]  # [B, C]
        return logits


class ResNetFPNPrototypeWithLog(nn.Module):
    def __init__(
        self,
        num_classes=4,
        embed_dim=256,
        proto_per_class=3,
        log_dim=10
    ):
        super().__init__()

        # image backbone
        self.backbone = ResNetFPN(out_channels=embed_dim)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # log encoder
        self.log_mlp = nn.Sequential(
            nn.Linear(log_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        # image + log fusion
        self.embed = nn.Linear(embed_dim * 3 + 64, embed_dim)

        self.proto_head = nn.Linear(embed_dim, num_classes)

    def forward(self, image, log_feat):
        # ---------- image branch ----------
        p2, p3, p4 = self.backbone(image)

        v2 = self.pool(p2).flatten(1)
        v3 = self.pool(p3).flatten(1)
        v4 = self.pool(p4).flatten(1)

        img_feat = torch.cat([v2, v3, v4], dim=1)

        # ---------- log branch ----------
        log_feat = self.log_mlp(log_feat)

        # ---------- fusion ----------
        feat = torch.cat([img_feat, log_feat], dim=1)
        z = self.embed(feat)

        logits = self.proto_head(z)
        return logits
