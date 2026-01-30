import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.c3 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.c5 = nn.Conv2d(in_ch, out_ch, 5, padding=2)
        self.c7 = nn.Conv2d(in_ch, out_ch, 7, padding=3)
        self.bn = nn.BatchNorm2d(out_ch * 3)

    def forward(self, x):
        x = torch.cat([self.c3(x), self.c5(x), self.c7(x)], dim=1)
        return F.relu(self.bn(x))


class MultiScaleCNNBackbone(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.m1 = MultiScaleBlock(3, 16)
        self.p1 = nn.MaxPool2d(2)
        self.m2 = MultiScaleBlock(48, 32)
        self.p2 = nn.MaxPool2d(2)
        self.m3 = MultiScaleBlock(96, 64)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(192, out_dim)

    def forward(self, x):
        x = self.p1(self.m1(x))
        x = self.p2(self.m2(x))
        x = self.m3(x)
        x = self.gap(x).flatten(1)
        return self.fc(x)


class MultiModalFaciesNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.img_net = MultiScaleCNNBackbone(128)
        self.log_net = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 32))
        self.classifier = nn.Sequential(nn.Linear(160, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, img, log):
        img_f = self.img_net(img)
        log_f = self.log_net(log)
        feat = torch.cat([img_f, log_f], dim=1)
        return self.classifier(feat)
